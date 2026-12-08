import json
from pathlib import Path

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

from model import FakedditMultimodalDataset, MultimodalFakedditNet, get_loss_function

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
OUTPUT_DIR = BASE_DIR / "outputs"
EVAL_DIR = OUTPUT_DIR / "eval"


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
        print("  => UNDERFITTING: Nên tăng EPOCHS, đổi backbone sang 'resnet18' hoặc tăng MAX_SAMPLES.")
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

    meta = joblib.load(CHECKPOINT_DIR / "preprocessor.pkl")
    ckpt = torch.load(CHECKPOINT_DIR / "best_model.pth", map_location=device, weights_only=False)
    cfg = ckpt["config"]

    model = MultimodalFakedditNet(
        vocab_size=cfg["vocab_size"],
        meta_dim=cfg["meta_dim"],
        num_classes=cfg["num_classes"],
        backbone_name=cfg["backbone_name"],
        pretrained=False,
        activation_name=cfg["activation_name"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    meta_test = meta["meta_preprocessor"].transform(test_df[meta["meta_cols"]]).astype(np.float32)

    test_dataset = FakedditMultimodalDataset(
        df=test_df,
        base_dir=BASE_DIR,
        vocab=meta["vocab"],
        meta_array=meta_test,
        text_col=meta["text_col"],
        max_len=meta["max_seq_len"],
        is_train=False,
    )
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=2, pin_memory=use_amp)
    criterion = get_loss_function(cfg["loss_name"], reduction="mean")

    total_loss = 0.0
    all_preds, all_targets, all_probs = [], [], []

    with torch.no_grad():
        for imgs, tokens, metas, labels, _ in tqdm(test_loader, desc="Đánh giá Test Set"):
            imgs = imgs.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)
            metas = metas.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs, tokens, metas)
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

    print("\n=== KẾT QUẢ ĐÁNH GIÁ FAKEDDIT MULTIMODAL (TẬP TEST) ===")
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
    print(classification_report(all_targets, all_preds, target_names=meta["class_names"], zero_division=0))

    # Vẽ Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(6.5, 5.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=meta["class_names"], yticklabels=meta["class_names"],
    )
    plt.title("Confusion Matrix (Fakeddit Test Set)")
    plt.xlabel("Nhãn dự đoán")
    plt.ylabel("Nhãn thực tế")
    plt.tight_layout()
    plt.savefig(EVAL_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    history_path = OUTPUT_DIR / "history.json"
    if history_path.exists():
        with open(history_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        diagnose_fit(history)
        plot_learning_curves(history, EVAL_DIR / "learning_curves.png")
        print(f"\n[DONE] Đã lưu biểu đồ đánh giá vào: {EVAL_DIR}")


if __name__ == "__main__":
    evaluate()