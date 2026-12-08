from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm import tqdm

from model import extract_engineered_features, tokenize_text

# ================= CẤU HÌNH ĐƯỜNG DẪN TƯƠNG ĐỐI =================
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FAKEDDIT_DIR = BASE_DIR / "data" / "raw" / "fakeddit"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
EDA_DIR = BASE_DIR / "outputs" / "eda"

# Chọn bài toán phân lớp của Fakeddit: "2_way_label" | "3_way_label" | "6_way_label"
TARGET_COL = "2_way_label"

# Gợi ý: Chạy thử với 20_000 mẫu trước (~2-3 phút/epoch trên RTX 3050),
# sau khi kiểm tra ổn định thì đổi thành None để chạy toàn bộ 100.000 mẫu.
MAX_SAMPLES: Optional[int] = 20000
MAX_VOCAB_SIZE = 20000
MAX_SEQ_LEN = 32
VERIFY_IMAGE_HEADER = False  # Đặt True nếu muốn mở kiểm tra từng file ảnh (chậm hơn lúc đầu)
RANDOM_STATE = 42

FAKEDDIT_LABEL_MAPS = {
    "2_way_label": {0: "Fake", 1: "Real"},
    "3_way_label": {0: "Real", 1: "Fake_TrueText", 2: "Fake_FalseText"},
    "6_way_label": {
        0: "True",
        1: "Satire_Parody",
        2: "Misleading",
        3: "Imposter",
        4: "False_Connection",
        5: "Manipulated",
    },
}


def scan_images(raw_dir: Path) -> Dict[str, str]:
    """Quét toàn bộ ảnh trong thư mục Kaggle giải nén -> map {tên_file_không_đuôi: đường_dẫn_tương_đối}."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    img_map = {}
    for p in raw_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            rel_path = p.relative_to(BASE_DIR).as_posix()
            img_map[p.stem] = rel_path
            img_map[p.name] = rel_path
    print(f"[INFO] Tìm thấy {len(img_map) // 2} ảnh hợp lệ trong {raw_dir}")
    return img_map


def load_raw_tables(raw_dir: Path) -> pd.DataFrame:
    """Tự động đọc các file CSV/TSV trong thư mục Fakeddit tải từ Kaggle."""
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục '{raw_dir}'. Hãy giải nén dataset Kaggle vào đúng đường dẫn này."
        )

    table_files = sorted(
        [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".tsv"}]
    )
    if not table_files:
        raise FileNotFoundError(f"Không tìm thấy file .csv hoặc .tsv nào trong '{raw_dir}'.")

    dfs = []
    for fpath in table_files:
        sep = "\t" if fpath.suffix.lower() == ".tsv" else ","
        try:
            part = pd.read_csv(fpath, sep=sep, low_memory=False)
            # Ghi nhận split có sẵn nếu tên file chứa train/val/test
            fname = fpath.stem.lower()
            if "train" in fname:
                part["_orig_split"] = "train"
            elif "val" in fname or "valid" in fname:
                part["_orig_split"] = "val"
            elif "test" in fname:
                part["_orig_split"] = "test"
            else:
                part["_orig_split"] = "all"
            dfs.append(part)
            print(f"[INFO] Đã đọc {fpath.name}: {len(part):,} dòng | Cột: {list(part.columns)[:8]}...")
        except Exception as exc:
            print(f"[WARN] Bỏ qua file {fpath.name}: {exc}")

    return pd.concat(dfs, ignore_index=True)


def detect_column(df: pd.DataFrame, candidates: List[str], role: str) -> str:
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Không tự nhận diện được cột {role}. Các cột hiện có trong file Kaggle: {list(df.columns)}"
    )


def resolve_image_paths(df: pd.DataFrame, img_map: Dict[str, str], raw_dir: Path) -> pd.Series:
    """Ánh xạ mỗi dòng dữ liệu sang đường dẫn ảnh tương đối an toàn."""
    img_col_candidates = ["image_path", "img_path", "image", "filename", "file_name", "img_name", "id"]
    present_cols = [c for c in img_col_candidates if c in df.columns]

    resolved = []
    for _, row in tqdm(df[present_cols].iterrows(), total=len(df), desc="Khớp đường dẫn ảnh"):
        found = None
        for col in present_cols:
            val = row[col]
            if pd.isna(val):
                continue
            val_str = str(val).strip()
            name_only = Path(val_str).name
            stem_only = Path(val_str).stem

            if name_only in img_map:
                found = img_map[name_only]
                break
            if stem_only in img_map:
                found = img_map[stem_only]
                break
            candidate_direct = raw_dir / val_str
            if candidate_direct.is_file():
                found = candidate_direct.relative_to(BASE_DIR).as_posix()
                break
        resolved.append(found)
    return pd.Series(resolved, index=df.index)


def build_vocab(texts: pd.Series, max_vocab_size: int) -> Dict[str, int]:
    counter = Counter()
    for t in texts.fillna("").astype(str):
        counter.update(tokenize_text(t))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, _ in counter.most_common(max_vocab_size - 2):
        vocab[word] = len(vocab)
    print(f"[INFO] Đã xây dựng từ vựng Vocab kích thước: {len(vocab):,} từ.")
    return vocab


def visualize_eda(
    df: pd.DataFrame,
    text_col: str,
    meta_num_cols: List[str],
    class_names: List[str],
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df_vis = df.copy()
    df_vis["class_name"] = df_vis["label_id"].map(lambda i: class_names[int(i)])

    # 1. Phân phối nhãn
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df_vis, x="class_name", palette="viridis")
    plt.title(f"Phân phối nhãn Fakeddit ({TARGET_COL})")
    plt.xlabel("Lớp")
    plt.ylabel("Số lượng mẫu")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_dir / "class_distribution.png", dpi=150)
    plt.close()

    # 2. Phân phối độ dài tiêu đề theo lớp
    plt.figure(figsize=(8, 4.5))
    sns.boxplot(data=df_vis, x="class_name", y="word_count", palette="Set2")
    plt.ylim(0, df_vis["word_count"].quantile(0.98) + 2)
    plt.title("Phân bố số từ trong tiêu đề theo từng lớp")
    plt.xlabel("Lớp")
    plt.ylabel("Số từ (word_count)")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(out_dir / "title_length_by_class.png", dpi=150)
    plt.close()

    # 3. Ma trận tương quan & Độ quan trọng các trường thông tin
    valid_num_cols = [c for c in meta_num_cols if c in df_vis.columns]
    if len(valid_num_cols) >= 2:
        plt.figure(figsize=(9, 7))
        corr = df_vis[valid_num_cols + ["label_id"]].corr()
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
        plt.title("Ma trận tương quan các trường Metadata & Ngôn ngữ")
        plt.tight_layout()
        plt.savefig(out_dir / "correlation_heatmap.png", dpi=150)
        plt.close()

        # Phân tích độ quan trọng đặc trưng trên tối đa 15.000 mẫu để chạy nhanh
        sub = df_vis.sample(n=min(15000, len(df_vis)), random_state=RANDOM_STATE)
        X_imp = sub[valid_num_cols].fillna(0)
        y_imp = sub["label_id"].to_numpy()

        rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
        rf.fit(X_imp, y_imp)
        mi = mutual_info_classif(X_imp, y_imp, random_state=RANDOM_STATE)

        imp_df = pd.DataFrame({
            "Feature": valid_num_cols,
            "RF_Importance": rf.feature_importances_,
            "Mutual_Info": mi,
        }).sort_values("RF_Importance", ascending=False)
        imp_df.to_csv(out_dir / "feature_importance.csv", index=False)

        print("\n--- PHÂN TÍCH CÁC TRƯỜNG CHỨA THÔNG TIN QUAN TRỌNG ---")
        print(imp_df.to_string(index=False))

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        sns.barplot(data=imp_df, x="RF_Importance", y="Feature", ax=axes[0], palette="Blues_r")
        axes[0].set_title("Độ quan trọng (Random Forest)")
        sns.barplot(
            data=imp_df.sort_values("Mutual_Info", ascending=False),
            x="Mutual_Info", y="Feature", ax=axes[1], palette="Greens_r",
        )
        axes[1].set_title("Thông tin tương hỗ (Mutual Info)")
        plt.tight_layout()
        plt.savefig(out_dir / "feature_importance.png", dpi=150)
        plt.close()

    # 4. Lưới hiển thị 6 mẫu ảnh + tiêu đề thực tế
    sample_rows = df_vis.sample(n=min(6, len(df_vis)), random_state=RANDOM_STATE)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, (_, row) in zip(axes.flatten(), sample_rows.iterrows()):
        try:
            img = Image.open(BASE_DIR / row["rel_image_path"]).convert("RGB")
            ax.imshow(img)
        except Exception:
            ax.text(0.5, 0.5, "Ảnh lỗi", ha="center", va="center")
        short_title = str(row[text_col])[:45] + ("..." if len(str(row[text_col])) > 45 else "")
        ax.set_title(f"[{row['class_name']}]\n{short_title}", fontsize=9)
        ax.axis("off")
    plt.suptitle("Mẫu dữ liệu đa phương thức Fakeddit (Ảnh + Tiêu đề)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_dir / "sample_multimodal_grid.png", dpi=150)
    plt.close()


def prepare_fakeddit() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_tables(RAW_FAKEDDIT_DIR)
    img_map = scan_images(RAW_FAKEDDIT_DIR)

    # Tự nhận diện cột văn bản & cột nhãn
    text_col = detect_column(df, ["clean_title", "title", "text", "caption"], "văn bản (tiêu đề)")
    target_candidates = [TARGET_COL, "2_way_label", "6_way_label", "3_way_label", "label", "target"]
    actual_target_col = detect_column(df, target_candidates, "nhãn phân lớp")
    print(f"[INFO] Cột tiêu đề: '{text_col}' | Cột nhãn: '{actual_target_col}'")

    # Loại bỏ thiếu nhãn/tiêu đề và ánh xạ đường dẫn ảnh
    df = df.dropna(subset=[actual_target_col, text_col]).reset_index(drop=True)
    df["rel_image_path"] = resolve_image_paths(df, img_map, RAW_FAKEDDIT_DIR)
    before_img = len(df)
    df = df.dropna(subset=["rel_image_path"]).reset_index(drop=True)
    print(f"[INFO] Giữ lại {len(df):,}/{before_img:,} mẫu có đủ ảnh + văn bản.")

    if VERIFY_IMAGE_HEADER:
        valid_mask = []
        for rel_p in tqdm(df["rel_image_path"], desc="Kiểm tra toàn vẹn ảnh"):
            try:
                with Image.open(BASE_DIR / rel_p) as im:
                    im.verify()
                valid_mask.append(True)
            except Exception:
                valid_mask.append(False)
        df = df[valid_mask].reset_index(drop=True)
        print(f"[INFO] Sau khi lọc ảnh hỏng còn: {len(df):,} mẫu.")

    # Chuẩn hóa nhãn -> label_id (0..C-1) và class_names dễ đọc
    unique_raw_labels = sorted(df[actual_target_col].unique().tolist())
    label_map_preset = FAKEDDIT_LABEL_MAPS.get(actual_target_col, {})
    raw_to_id = {val: idx for idx, val in enumerate(unique_raw_labels)}
    class_names = [str(label_map_preset.get(val, val)) for val in unique_raw_labels]
    df["label_id"] = df[actual_target_col].map(raw_to_id).astype(int)

    # Trích xuất thêm đặc trưng ngôn ngữ (phục vụ cả model và rule.txt)
    df = extract_engineered_features(df, text_col)

    # Giới hạn số mẫu (stratified) nếu bật MAX_SAMPLES để train nhanh trên RTX 3050
    if MAX_SAMPLES is not None and len(df) > MAX_SAMPLES:
        df, _ = train_test_split(
            df, train_size=MAX_SAMPLES, stratify=df["label_id"], random_state=RANDOM_STATE
        )
        df = df.reset_index(drop=True)
        print(f"[INFO] Đã lấy mẫu cân bằng {len(df):,} dòng (MAX_SAMPLES={MAX_SAMPLES}).")

    # Xác định các cột metadata số & phân loại hiện có trong bản Kaggle
    candidate_num_cols = [
        "score", "num_comments", "upvote_ratio",
        "title_len", "word_count", "excl_count", "quest_count", "digit_count", "upper_ratio",
    ]
    num_cols = [c for c in candidate_num_cols if c in df.columns]
    # Bảo đảm kiểu số cho các cột metadata gốc
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    candidate_cat_cols = ["subreddit", "domain"]
    cat_cols = [c for c in candidate_cat_cols if c in df.columns]
    # Giới hạn top 25 giá trị phổ biến nhất cho mỗi cột category để tránh bùng nổ chiều One-Hot
    for c in cat_cols:
        top_vals = df[c].fillna("unknown").astype(str).value_counts().head(25).index
        df[c] = df[c].fillna("unknown").astype(str).where(df[c].astype(str).isin(top_vals), "other")

    # Phân tích & vẽ biểu đồ EDA
    visualize_eda(df, text_col, num_cols, class_names, EDA_DIR)

    # Chia Train (70%) / Val (15%) / Test (15%)
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["label_id"], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label_id"], random_state=RANDOM_STATE
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Fit Vocab và Metadata Preprocessor CHỈ trên tập train (chống data leakage)
    vocab = build_vocab(train_df[text_col], max_vocab_size=MAX_VOCAB_SIZE)

    transformers = [("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]), num_cols)]
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols))

    meta_preprocessor = ColumnTransformer(transformers=transformers)
    meta_train_sample = meta_preprocessor.fit_transform(train_df[num_cols + cat_cols])
    meta_dim = int(meta_train_sample.shape[1])

    # Lưu thống kê mặc định cho giao diện Streamlit (test.py)
    raw_meta_input_cols = [c for c in ["score", "num_comments", "upvote_ratio"] if c in num_cols]
    meta_defaults = {}
    for c in raw_meta_input_cols:
        meta_defaults[c] = {
            "type": "num",
            "default": float(train_df[c].median()) if not np.isnan(train_df[c].median()) else 0.0,
        }
    for c in cat_cols:
        opts = sorted(train_df[c].unique().tolist())
        meta_defaults[c] = {"type": "cat", "options": opts, "default": opts[0]}

    # Chỉ giữ các cột cần thiết trong file manifest CSV để tiết kiệm ổ cứng & RAM
    keep_cols = list(dict.fromkeys(["rel_image_path", text_col, "label_id"] + num_cols + cat_cols))
    train_df[keep_cols].to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df[keep_cols].to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df[keep_cols].to_csv(PROCESSED_DIR / "test.csv", index=False)

    joblib.dump({
        "vocab": vocab,
        "max_seq_len": MAX_SEQ_LEN,
        "text_col": text_col,
        "target_col": actual_target_col,
        "class_names": class_names,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "meta_cols": num_cols + cat_cols,
        "meta_preprocessor": meta_preprocessor,
        "meta_dim": meta_dim,
        "meta_defaults": meta_defaults,
    }, CHECKPOINT_DIR / "preprocessor.pkl")

    print(f"\n[DONE] Tiền xử lý Fakeddit hoàn tất!")
    print(f"       Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    print(f"       Số chiều Metadata sau mã hóa: {meta_dim} | Số lớp: {len(class_names)} ({class_names})")
    print(f"       Biểu đồ EDA đã lưu tại: {EDA_DIR}")


if __name__ == "__main__":
    prepare_fakeddit()