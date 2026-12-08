import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from transformers import AutoTokenizer

from faiss_manager import FaissKnowledgeBase
from model import (
    DEFAULT_TEXT_MODEL,
    ExpertRuleEngine,
    MultimodalFakeNewsNet,
    extract_engineered_features,
    format_e5_text,
    get_image_transforms,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RULE_PATH = BASE_DIR / "rules" / "rule.txt"

st.set_page_config(page_title="Multimodal Fake News Detector", layout="wide")


def _find_preprocessor_path() -> Path:
    for path in [
        MODELS_DIR / "preprocessor.pkl",
        BASE_DIR / "checkpoints" / "preprocessor.pkl",
    ]:
        if path.exists():
            return path
    raise FileNotFoundError("Không tìm thấy preprocessor.pkl trong models/ hoặc checkpoints/.")


@st.cache_resource
def load_artifacts():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    meta = joblib.load(_find_preprocessor_path())
    ckpt = torch.load(
        MODELS_DIR / "best_multilingual_model.pth",
        map_location=device,
        weights_only=False,
    )
    cfg = ckpt["config"]

    text_model_name = cfg.get("text_model_name", DEFAULT_TEXT_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(text_model_name)

    model = MultimodalFakeNewsNet(
        meta_dim=cfg["meta_dim"],
        num_classes=cfg["num_classes"],
        text_model_name=text_model_name,
        freeze_text_layers=cfg.get("freeze_text_layers", 9),
        backbone_name=cfg["backbone_name"],
        pretrained=False,
        activation_name=cfg["activation_name"],
        dropout=cfg["dropout"],
        meta_dropout_p=cfg.get("meta_dropout_p", 0.50),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    transform = get_image_transforms(is_train=False)
    rule_engine = ExpertRuleEngine(RULE_PATH)

    faiss_kb = FaissKnowledgeBase(MODELS_DIR / "faiss_store")
    has_faiss = faiss_kb.load()

    return model, meta, cfg, tokenizer, transform, rule_engine, faiss_kb, has_faiss, device


@torch.no_grad()
def predict_single(
    model,
    meta,
    cfg,
    tokenizer,
    transform,
    faiss_kb,
    has_faiss: bool,
    device,
    pil_img: Image.Image,
    row_df: pd.DataFrame,
    use_metadata: bool = True,
):
    text_col = cfg.get("text_col", meta["text_col"])
    meta_cols = cfg.get("meta_cols", meta["meta_cols"])
    class_names = cfg.get("class_names", meta["class_names"])
    max_seq_len = cfg.get("max_seq_len", 64)

    row_enriched = extract_engineered_features(row_df, text_col)
    img_tensor = transform(pil_img.convert("RGB")).unsqueeze(0).to(device)

    title_text = str(row_enriched[text_col].iloc[0])
    enc = tokenizer(
        [format_e5_text(title_text, prefix="passage: ")],
        padding=True,
        truncation=True,
        max_length=max_seq_len,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attn_mask = enc["attention_mask"].to(device)

    if use_metadata:
        for col in meta_cols:
            if col not in row_enriched.columns:
                row_enriched[col] = 0.0
        meta_vec = meta["meta_preprocessor"].transform(row_enriched[meta_cols]).astype(np.float32)
        meta_tensor = torch.tensor(meta_vec, dtype=torch.float32, device=device)
        meta_mask = torch.ones((1, 1), dtype=torch.float32, device=device)
    else:
        meta_tensor = None
        meta_mask = None

    logits = model(img_tensor, input_ids, attn_mask, meta_tensor, meta_mask)
    model_probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    neighbors = []
    faiss_weight = 0.0
    final_probs = model_probs.copy()

    if has_faiss:
        q_emb = model.extract_faiss_embedding(img_tensor, input_ids, attn_mask).squeeze(0).cpu().numpy()
        neighbors = faiss_kb.search(q_emb, top_k=5)
        final_probs, faiss_weight = faiss_kb.fuse_probabilities(
            model_probs=model_probs,
            neighbors=neighbors,
            num_classes=len(class_names),
        )

    pred_idx = int(np.argmax(final_probs))
    return class_names[pred_idx], final_probs, model_probs, row_enriched, neighbors, faiss_weight


def render_result(
    pred_label,
    final_probs,
    model_probs,
    class_names,
    row_enriched,
    rule_engine,
    neighbors,
    faiss_weight,
):
    confidence = float(np.max(final_probs)) * 100
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.metric("Kết quả phân loại (AI)", pred_label, f"Độ tin cậy: {confidence:.2f}%")
        if faiss_weight > 0:
            nn_idx = int(np.argmax(model_probs))
            st.caption(
                f"Xác suất gốc (NN): `{class_names[nn_idx]}` ({model_probs[nn_idx]*100:.1f}%) "
                f"| Trọng số FAISS: `{faiss_weight:.2f}`"
            )

        triggered = rule_engine.evaluate_row(row_enriched)
        if triggered:
            st.markdown("**Nhận định từ luật chuyên gia (`rule.txt`):**")
            for r in triggered:
                if r["target_label"].lower() == pred_label.lower():
                    st.success(f"Đồng thuận ({r['target_label']}): {r['description']}")
                else:
                    st.warning(f"Cảnh báo lệch (Luật chọn {r['target_label']}): {r['description']}")
        else:
            st.info("Bài đăng không kích hoạt luật cứng nào trong `rule.txt`.")

    with c2:
        fig, ax = plt.subplots(figsize=(5.5, 3.2))
        ax.bar(class_names, final_probs, color="#2E86AB")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Xác suất")
        ax.set_title("Xác suất dự đoán theo từng lớp")
        for i, v in enumerate(final_probs):
            ax.text(i, v + 0.02, f"{v*100:.1f}%", ha="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    if neighbors:
        with st.expander("Top bài báo tương đồng từ kho FAISS", expanded=False):
            for i, nb in enumerate(neighbors, 1):
                st.write(
                    f"**{i}. [{nb['label_name']} | sim={nb['similarity']:.3f} | {nb['source']}]** "
                    f"{nb['title']}"
                )


def main():
    st.title("Phát hiện tin giả đa phương thức (Song ngữ Anh–Việt)")

    ckpt_path = MODELS_DIR / "best_multilingual_model.pth"
    if not ckpt_path.exists():
        st.error(
            "Chưa tìm thấy `models/best_multilingual_model.pth`. "
            "Hãy chạy `python src/prepare_dataset.py` và `python src/train.py` trước."
        )
        return

    (
        model,
        meta,
        cfg,
        tokenizer,
        transform,
        rule_engine,
        faiss_kb,
        has_faiss,
        device,
    ) = load_artifacts()

    class_names = cfg.get("class_names", meta["class_names"])
    text_col = cfg.get("text_col", meta["text_col"])

    with st.sidebar:
        st.header("Cấu hình mô hình")
        if device.type == "cuda":
            st.success(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            st.info("Thiết bị: CPU")
        st.write(f"**Backbone ảnh:** `{cfg['backbone_name']}`")
        st.write(f"**Text Encoder:** `{cfg.get('text_model_name', DEFAULT_TEXT_MODEL)}`")
        st.write(f"**Hàm kích hoạt:** `{cfg['activation_name']}`")
        st.write(f"**Hàm Loss:** `{cfg['loss_name']}`")
        st.write(f"**Nhãn lớp:** `{', '.join(class_names)}`")
        st.write(f"**FAISS Index:** `{'Đã nạp' if has_faiss else 'Chưa có'}`")

    tab1, tab2 = st.tabs(["Kiểm thử bài đăng mới (Ảnh + Tiêu đề)", "Thử ngẫu nhiên từ tập Test"])

    # ================= TAB 1: NHẬP BÀI ĐĂNG MỚI =================
    with tab1:
        col_img, col_form = st.columns([1, 1.4])
        with col_img:
            uploaded_img = st.file_uploader("Tải lên ảnh bài đăng", type=["jpg", "jpeg", "png", "webp"])
            pil_img = None
            if uploaded_img is not None:
                pil_img = Image.open(uploaded_img).convert("RGB")
                st.image(pil_img, caption="Ảnh đầu vào", use_container_width=True)

        with col_form:
            title_input = st.text_area("Tiêu đề bài đăng (Tiếng Anh hoặc Tiếng Việt)", height=90)
            row_data = {text_col: title_input}

            use_metadata = st.checkbox(
                "Sử dụng Metadata mạng xã hội (Reddit)",
                value=True,
                help="Bỏ chọn nếu kiểm thử bài báo điện tử không có điểm upvote/comment.",
            )

            if use_metadata:
                meta_cols_ui = st.columns(2)
                for idx, (col_name, stat) in enumerate(meta["meta_defaults"].items()):
                    with meta_cols_ui[idx % 2]:
                        if stat["type"] == "num":
                            row_data[col_name] = st.number_input(col_name, value=float(stat["default"]))
                        else:
                            row_data[col_name] = st.selectbox(col_name, options=stat["options"])

        if st.button("Phân tích & Dự đoán", type="primary"):
            if pil_img is None or not title_input.strip():
                st.warning("Vui lòng tải lên cả ảnh và nhập tiêu đề bài đăng.")
            else:
                pred_label, final_probs, model_probs, row_enriched, neighbors, faiss_weight = (
                    predict_single(
                        model,
                        meta,
                        cfg,
                        tokenizer,
                        transform,
                        faiss_kb,
                        has_faiss,
                        device,
                        pil_img,
                        pd.DataFrame([row_data]),
                        use_metadata=use_metadata,
                    )
                )
                render_result(
                    pred_label,
                    final_probs,
                    model_probs,
                    class_names,
                    row_enriched,
                    rule_engine,
                    neighbors,
                    faiss_weight,
                )

    # ================= TAB 2: BỐC NGẪU NHIÊN TỪ TẬP TEST =================
    with tab2:
        test_csv = DATA_DIR / "test.csv"
        if not test_csv.exists():
            st.info("Chưa có file `data/processed/test.csv`.")
        else:
            if st.button("Lấy ngẫu nhiên 1 mẫu từ tập Test"):
                test_df = pd.read_csv(test_csv)
                sample = test_df.sample(1).iloc[0]
                true_label = class_names[int(sample["label_id"])]
                pil_img = Image.open(BASE_DIR / sample["rel_image_path"]).convert("RGB")

                c_left, c_right = st.columns([1, 1.5])
                with c_left:
                    st.image(pil_img, caption=f"Nhãn thực tế: {true_label}", use_container_width=True)
                with c_right:
                    st.markdown(f"**Tiêu đề:** {sample[text_col]}")
                    st.markdown(f"**Nhãn thực tế (Ground Truth):** `{true_label}`")
                    pred_label, final_probs, model_probs, row_enriched, neighbors, faiss_weight = (
                        predict_single(
                            model,
                            meta,
                            cfg,
                            tokenizer,
                            transform,
                            faiss_kb,
                            has_faiss,
                            device,
                            pil_img,
                            pd.DataFrame([sample]),
                            use_metadata=True,
                        )
                    )
                    render_result(
                        pred_label,
                        final_probs,
                        model_probs,
                        class_names,
                        row_enriched,
                        rule_engine,
                        neighbors,
                        faiss_weight,
                    )


if __name__ == "__main__":
    main()
