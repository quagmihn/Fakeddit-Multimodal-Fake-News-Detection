import json
import os
from pathlib import Path
from typing import Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import (
    DEFAULT_TEXT_MODEL,
    FakedditMultimodalDataset,
    MultimodalCollator,
    MultimodalFakeNewsNet,
    extract_engineered_features,
    get_loss_function,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
EVAL_DIR = REPORTS_DIR / "eval"


def load_preprocessor_meta() -> dict:
    candidates = [
        MODELS_DIR / "preprocessor.pkl",
        BASE_DIR / "checkpoints" / "preprocessor.pkl",
    ]
    for path in candidates:
        if path.exists():
            print(f"[INFO] Nạp preprocessor từ: {path}")
            return joblib.load(path)
    raise FileNotFoundError("Không tìm thấy preprocessor.pkl trong models/ hoặc checkpoints/.")


def maybe_merge_vietnamese_data(
    base_df: pd.DataFrame, vi_csv_path: Path, meta_cols: list, text_col: str
) -> Tuple[pd.DataFrame, np.ndarray]:
    has_meta = np.ones(len(base_df), dtype=np.float32)
    if not vi_csv_path.exists():
        return base_df, has_meta

    vi_df = pd.read_csv(vi_csv_path)
    vi_df = extract_engineered_features(vi_df, text_col)
    for col in meta_cols:
        if col not in vi_df.columns:
            vi_df[col] = 0.0

    combined = pd.concat([base_df, vi_df], ignore_index=True)
    vi_has_meta = np.zeros(len(vi_df), dtype=np.float32)
    print(f"[DATA] Đã gộp thêm {len(vi_df):,} mẫu tiếng Việt từ {vi_csv_path.name}")
    return combined, np.concatenate([has_meta, vi_has_meta])


def diagnose_fit(history: dict) -> None:
    best_idx = int(np.argmin(history["val_loss"]))
    tr_loss, va_loss = history["train_loss"][best_idx], history["val_loss"][best_idx]
    tr_acc, va_acc = history["train_acc"][best_idx], history["val_acc"][best_idx]
    acc_gap = tr_acc - va_acc
    loss_gap = va_loss - tr_loss

    print("\n--- CHẨN ĐOÁN OVERFITTING / UNDERFITTING ---")
    print(f"Tại Epoch tốt nhất (#{best_idx + 1}):")
    print(f"  Train Loss: {tr_loss:.4f} | Val Loss: {va_loss:.4f} (Lệch: {loss_gap:+.4f})")
    print(f"  Train Acc : {tr_acc:.4f} | Val Acc : {va_acc:.4f} (Lệch: {acc_gap:+.4f})")

    if tr_acc < 0.72 and va_acc < 0.72:
        print("  => UNDERFITTING: Nên tăng EPOCHS, mở khóa thêm lớp text hoặc tăng MAX_SAMPLES.")
    elif acc_gap > 0.08 or loss_gap > 0.15:
        print("  => OVERFITTING: Nên tăng DROPOUT (0.35-0.45), WEIGHT_DECAY hoặc mở rộng dữ liệu train.")
    else:
        print("  => GOOD FIT: Mô hình tổng quát hóa tốt trên tập validation.")


def plot_learning_curves(history: dict, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    for ax, key, title in [
        (axes[0], "loss", "Loss theo Epoch"),
        (axes[1], "acc", "Accuracy theo Epoch"),
        (axes[2], "f1", "Macro F1-Score theo Epoch"),
    ]:
        ax.plot(epochs, history[f"train_{key}"], label=f"Train {key.upper()}", linewidth=2)
        ax.plot(epochs, history[f"val_{key}"], label=f"Val {key.upper()}", linewidth=2)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def evaluate() -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    meta = load_preprocessor_meta()
    ckpt_path = MODELS_DIR / "best_multilingual_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint mô hình tại: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]

    text_col = cfg.get("text_col", meta["text_col"])
    meta_cols = cfg.get("meta_cols", meta["meta_cols"])
    class_names = cfg.get("class_names", meta["class_names"])
    text_model_name = cfg.get("text_model_name", DEFAULT_TEXT_MODEL)
    max_seq_len = cfg.get("max_seq_len", 64)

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

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_df = extract_engineered_features(test_df, text_col)
    test_df, test_has_meta = maybe_merge_vietnamese_data(
        test_df, DATA_DIR / "test_vi.csv", meta_cols, text_col
    )
    meta_test = meta["meta_preprocessor"].transform(test_df[meta_cols]).astype(np.float32)

    test_dataset = FakedditMultimodalDataset(
        df=test_df,
        base_dir=BASE_DIR,
        meta_array=meta_test,
        text_col=text_col,
        is_train=False,
        has_metadata=test_has_meta,
    )
    collator = MultimodalCollator(tokenizer_name=text_model_name, max_len=max_seq_len)
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=2,
        pin_memory=use_amp,
        collate_fn=collator,
    )
    criterion = get_loss_function(cfg["loss_name"], reduction="mean")

    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for imgs, input_ids, attn_mask, metas, meta_masks, labels, _ in tqdm(
            test_loader, desc="Đánh giá Test Set"
        ):
            imgs = imgs.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            metas = metas.to(device, non_blocking=True)
            meta_masks = meta_masks.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs, input_ids, attn_mask, metas, meta_masks)
                loss = criterion(logits, labels)

            probs = torch.softmax(logits.float(), dim=1)
            total_loss += loss.item() * imgs.size(0)
            all_preds.extend(torch.argmax(probs, dim=1).cpu().numpy())
            all_targets.extend(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_probs = np.vstack(all_probs)
    test_loss = total_loss / len(test_dataset)
    acc = accuracy_score(all_targets, all_preds)
    prec = precision_score(all_targets, all_preds, average="macro", zero_division=0)
    rec = recall_score(all_targets, all_preds, average="macro", zero_division=0)
    f1_mac = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    f1_w = f1_score(all_targets, all_preds, average="weighted", zero_division=0)

    print("\n=== KẾT QUẢ ĐÁNH GIÁ MULTIMODAL FAKE NEWS (TẬP TEST) ===")
    print(f"Test Loss        : {test_loss:.4f}")
    print(f"Accuracy         : {acc:.4f}")
    print(f"Precision (Macro): {prec:.4f}")
    print(f"Recall    (Macro): {rec:.4f}")
    print(f"F1-Score  (Macro): {f1_mac:.4f}")
    print(f"F1-Score (Weight): {f1_w:.4f}")

    try:
        if cfg["num_classes"] == 2:
            auc = roc_auc_score(all_targets, all_probs[:, 1])
        else:
            auc = roc_auc_score(all_targets, all_probs, multi_class="ovr", average="macro")
        print(f"ROC-AUC          : {auc:.4f}")
    except Exception:
        pass

    print("\n--- BÁO CÁO CHI TIẾT TỪNG LỚP ---")
    print(classification_report(all_targets, all_preds, target_names=class_names, zero_division=0))

    # Vẽ Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.title("Confusion Matrix (Multimodal Test Set)")
    plt.xlabel("Nhãn dự đoán")
    plt.ylabel("Nhãn thực tế")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    history_path = REPORTS_DIR / "history_multilingual.json"
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        diagnose_fit(history)
        plot_learning_curves(history, EVAL_DIR / "learning_curves.png")
        print(f"\n[DONE] Đã lưu biểu đồ đánh giá vào: {EVAL_DIR}")


if __name__ == "__main__":
    evaluate()
