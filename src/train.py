import gc
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import (
    ExpertRuleEngine,
    FakedditMultimodalDataset,
    MultimodalFakedditNet,
    get_loss_function,
)

# ================= CẤU HÌNH HUẤN LUYỆN (TỐI ƯU RTX 3050 6GB + 12GB RAM) =================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
OUTPUT_DIR = BASE_DIR / "outputs"
RULE_PATH = BASE_DIR / "rules" / "rule.txt"

BATCH_SIZE = 32              # VRAM ~2.2GB với MobileNetV3-Small + AMP
GRAD_ACCUM_STEPS = 2         # Tích lũy gradient -> tương đương Effective Batch Size = 64
LEARNING_RATE = 1e-3         # Learning rate cho nhánh Text + Metadata + Fusion
BACKBONE_LR = 2e-4           # Learning rate nhỏ hơn cho CNN Pretrained để không phá trọng số gốc
WEIGHT_DECAY = 1e-4
EPOCHS = 15
BACKBONE_NAME = "mobilenet_v3_small"  # Đổi sang "resnet18" nếu muốn mô hình sâu hơn
FREEZE_BACKBONE = False      # Đặt True nếu muốn train cực nhanh trong 2-3 epoch đầu
ACTIVATION_NAME = "gelu"     # relu | leaky_relu | gelu | silu | tanh | sigmoid
LOSS_NAME = "focal"          # cross_entropy | focal | label_smoothing
DROPOUT = 0.30
NUM_WORKERS = 2              # Giữ <= 2 để không tràn 12GB RAM
EARLY_STOPPING_PATIENCE = 5
SEED = 42


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[GPU] Đang sử dụng: {gpu_name} ({vram_gb:.2f} GB VRAM) | AMP FP16: Bật")
        torch.backends.cudnn.benchmark = True
        return device
    print("[CPU] Không phát hiện CUDA, chuyển sang CPU.")
    return torch.device("cpu")


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer = None,
    scaler: torch.amp.GradScaler = None,
    use_amp: bool = False,
    grad_accum_steps: int = 1,
    desc: str = "Train",
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds, all_targets = [], []

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(enumerate(loader), total=len(loader), desc=desc, leave=False)
    context = torch.enable_grad() if is_train else torch.no_grad()

    with context:
        for step, (imgs, tokens, metas, labels, weights) in pbar:
            imgs = imgs.to(device, non_blocking=True)
            tokens = tokens.to(device, non_blocking=True)
            metas = metas.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)

            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(imgs, tokens, metas)
                    per_sample_loss = criterion(logits, labels)
                    raw_loss = (per_sample_loss * weights).mean()
                    loss = raw_loss / grad_accum_steps if is_train else raw_loss

                if is_train:
                    scaler.scale(loss).backward()
                    if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
            else:
                logits = model(imgs, tokens, metas)
                per_sample_loss = criterion(logits, labels)
                raw_loss = (per_sample_loss * weights).mean()
                loss = raw_loss / grad_accum_steps if is_train else raw_loss

                if is_train:
                    loss.backward()
                    if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

            batch_sz = imgs.size(0)
            total_loss += raw_loss.item() * batch_sz
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

            if step % 20 == 0:
                vram_mb = torch.cuda.memory_allocated() / (1024 ** 2) if use_amp else 0.0
                pbar.set_postfix(loss=f"{raw_loss.item():.4f}", vram=f"{vram_mb:.0f}MB")

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    return avg_loss, acc, f1


def train() -> None:
    set_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    use_amp = device.type == "cuda"

    # Nạp preprocessor và manifest CSV
    meta = joblib.load(CHECKPOINT_DIR / "preprocessor.pkl")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    meta_train = meta["meta_preprocessor"].transform(train_df[meta["meta_cols"]]).astype(np.float32)
    meta_val = meta["meta_preprocessor"].transform(val_df[meta["meta_cols"]]).astype(np.float32)

    # Tích hợp luật chuyên gia từ rule.txt
    rule_engine = ExpertRuleEngine(RULE_PATH)
    sample_weights, matched_rules = rule_engine.compute_sample_weights(
        train_df, train_df["label_id"].to_numpy(), meta["class_names"]
    )
    print(f"[RULE] Số mẫu train khớp luật chuyên gia và được tăng trọng số: {matched_rules:,}")

    train_dataset = FakedditMultimodalDataset(
        df=train_df,
        base_dir=BASE_DIR,
        vocab=meta["vocab"],
        meta_array=meta_train,
        text_col=meta["text_col"],
        max_len=meta["max_seq_len"],
        is_train=True,
        sample_weights=sample_weights,
    )
    val_dataset = FakedditMultimodalDataset(
        df=val_df,
        base_dir=BASE_DIR,
        vocab=meta["vocab"],
        meta_array=meta_val,
        text_col=meta["text_col"],
        max_len=meta["max_seq_len"],
        is_train=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        persistent_workers=(NUM_WORKERS > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        persistent_workers=(NUM_WORKERS > 0),
    )

    # Tính trọng số cân bằng lớp
    y_train_np = train_df["label_id"].to_numpy()
    cls_w = compute_class_weight("balanced", classes=np.unique(y_train_np), y=y_train_np)
    class_weights = torch.tensor(cls_w, dtype=torch.float32, device=device)

    model = MultimodalFakedditNet(
        vocab_size=len(meta["vocab"]),
        meta_dim=meta["meta_dim"],
        num_classes=len(meta["class_names"]),
        backbone_name=BACKBONE_NAME,
        pretrained=True,
        freeze_backbone=FREEZE_BACKBONE,
        activation_name=ACTIVATION_NAME,
        dropout=DROPOUT,
    ).to(device)

    # Tách Learning Rate: thấp cho CNN Pretrained, cao hơn cho Text/Metadata/Fusion
    backbone_params = [p for p in model.image_backbone.parameters() if p.requires_grad]
    other_params = [
        p for n, p in model.named_parameters()
        if not n.startswith("image_backbone.") and p.requires_grad
    ]
    param_groups = [{"params": other_params, "lr": LEARNING_RATE}]
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": BACKBONE_LR})

    criterion = get_loss_function(LOSS_NAME, class_weights=class_weights, reduction="none")
    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": [],
        "train_f1": [], "val_f1": [],
    }
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_path = CHECKPOINT_DIR / "best_model.pth"

    print("\n--- BẮT ĐẦU HUẤN LUYỆN MULTIMODAL FAKEDDIT ---")
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc, tr_f1 = run_epoch(
            model, train_loader, criterion, device, optimizer, scaler, use_amp,
            grad_accum_steps=GRAD_ACCUM_STEPS, desc=f"Epoch {epoch:02d}/{EPOCHS} [Train]",
        )
        va_loss, va_acc, va_f1 = run_epoch(
            model, val_loader, criterion, device, None, None, use_amp,
            grad_accum_steps=1, desc=f"Epoch {epoch:02d}/{EPOCHS} [Val]",
        )

        scheduler.step(va_loss)

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(va_f1)

        lr_head = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{EPOCHS} | LR: {lr_head:.1e} | "
            f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f} F1: {tr_f1:.4f} | "
            f"Val Loss: {va_loss:.4f} Acc: {va_acc:.4f} F1: {va_f1:.4f}"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": {
                    "vocab_size": len(meta["vocab"]),
                    "meta_dim": int(meta["meta_dim"]),
                    "num_classes": len(meta["class_names"]),
                    "backbone_name": BACKBONE_NAME,
                    "activation_name": ACTIVATION_NAME,
                    "loss_name": LOSS_NAME,
                    "dropout": float(DROPOUT),
                },
                "best_val_loss": float(best_val_loss),
                "best_val_f1": float(va_f1),
            }, best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"[EARLY STOPPING] Dừng sớm tại epoch {epoch}.")
                break

        if use_amp:
            torch.cuda.empty_cache()
        gc.collect()

    with open(OUTPUT_DIR / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\n[DONE] Đã lưu trọng số tốt nhất tại: {best_model_path}")


if __name__ == "__main__":
    train()