import gc
import json
import os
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
    DEFAULT_TEXT_MODEL,
    ExpertRuleEngine,
    FakedditMultimodalDataset,
    MultimodalCollator,
    MultimodalFakeNewsNet,
    extract_engineered_features,
    get_loss_function,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ================= CẤU HÌNH HUẤN LUYỆN (TỐI ƯU RTX 3050 6GB + 12GB RAM) =================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
RULE_PATH = BASE_DIR / "rules" / "rule.txt"

TEXT_MODEL_NAME = DEFAULT_TEXT_MODEL  # intfloat/multilingual-e5-small
FREEZE_TEXT_LAYERS = 9                # Đóng băng 9/12 lớp đầu để giữ chuẩn song ngữ Anh-Việt
BACKBONE_NAME = "resnet18"            # "resnet18" hoặc "mobilenet_v3_small"
FREEZE_VISION = False
MAX_SEQ_LEN = 64                      # Đủ cho tiêu đề tiếng Anh & tiếng Việt

BATCH_SIZE = 16                       # An toàn cho 6GB VRAM khi chạy ResNet18 + E5-small
GRAD_ACCUM_STEPS = 4                  # Effective Batch Size = 64
HEAD_LR = 1e-3
VISION_LR = 2e-4
TEXT_LR = 3e-5                        # LR nhỏ cho Transformer để không làm quên tiếng Việt
WEIGHT_DECAY = 1e-4
EPOCHS = 12
ACTIVATION_NAME = "gelu"
LOSS_NAME = "focal"
DROPOUT = 0.30
META_DROPOUT_P = 0.50                 # 50% xác suất ẩn metadata khi train
NUM_WORKERS = 2
EARLY_STOPPING_PATIENCE = 4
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
        print(f"[GPU] {gpu_name} ({vram_gb:.2f} GB VRAM) | AMP FP16: Bật")
        torch.backends.cudnn.benchmark = True
        return device
    print("[CPU] Không phát hiện CUDA, chuyển sang CPU.")
    return torch.device("cpu")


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
    """
    Hỗ trợ tự động gộp thêm tập dữ liệu báo chí tiếng Việt (nếu có) với các cột tối thiểu:
    [text_col, 'rel_image_path', 'label_id'].
    Các mẫu tiếng Việt không có metadata Reddit sẽ tự động đánh dấu has_metadata = 0.
    """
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
        for step, (imgs, input_ids, attn_mask, metas, meta_masks, labels, weights) in pbar:
            imgs = imgs.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            metas = metas.to(device, non_blocking=True)
            meta_masks = meta_masks.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)

            if use_amp and scaler is not None:
                with torch.amp.autocast("cuda"):
                    logits = model(imgs, input_ids, attn_mask, metas, meta_masks)
                    per_sample_loss = criterion(logits, labels)
                    raw_loss = (per_sample_loss * weights).mean()
                    loss = raw_loss / grad_accum_steps if is_train else raw_loss

                if is_train:
                    scaler.scale(loss).backward()
                    if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
            else:
                logits = model(imgs, input_ids, attn_mask, metas, meta_masks)
                per_sample_loss = criterion(logits, labels)
                raw_loss = (per_sample_loss * weights).mean()
                loss = raw_loss / grad_accum_steps if is_train else raw_loss

                if is_train:
                    loss.backward()
                    if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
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
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    device = get_device()
    use_amp = device.type == "cuda"

    meta = load_preprocessor_meta()
    text_col = meta["text_col"]
    meta_cols = meta["meta_cols"]
    class_names = meta["class_names"]

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")

    # Cập nhật lại đặc trưng ngôn ngữ chuẩn Unicode
    train_df = extract_engineered_features(train_df, text_col)
    val_df = extract_engineered_features(val_df, text_col)

    # Tùy chọn gộp thêm tập tin tức tiếng Việt (nếu bạn đặt file train_vi.csv / val_vi.csv)
    train_df, train_has_meta = maybe_merge_vietnamese_data(
        train_df, DATA_DIR / "train_vi.csv", meta_cols, text_col
    )
    val_df, val_has_meta = maybe_merge_vietnamese_data(
        val_df, DATA_DIR / "val_vi.csv", meta_cols, text_col
    )

    meta_train = meta["meta_preprocessor"].transform(train_df[meta_cols]).astype(np.float32)
    meta_val = meta["meta_preprocessor"].transform(val_df[meta_cols]).astype(np.float32)

    # Trọng số từ luật chuyên gia
    rule_engine = ExpertRuleEngine(RULE_PATH)
    sample_weights, matched_rules = rule_engine.compute_sample_weights(
        train_df, train_df["label_id"].to_numpy(), class_names
    )
    print(f"[RULE] Số mẫu train khớp luật chuyên gia: {matched_rules:,}")

    train_dataset = FakedditMultimodalDataset(
        df=train_df,
        base_dir=BASE_DIR,
        meta_array=meta_train,
        text_col=text_col,
        is_train=True,
        sample_weights=sample_weights,
        has_metadata=train_has_meta,
    )
    val_dataset = FakedditMultimodalDataset(
        df=val_df,
        base_dir=BASE_DIR,
        meta_array=meta_val,
        text_col=text_col,
        is_train=False,
        has_metadata=val_has_meta,
    )

    collator = MultimodalCollator(tokenizer_name=TEXT_MODEL_NAME, max_len=MAX_SEQ_LEN)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        persistent_workers=(NUM_WORKERS > 0),
        drop_last=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=use_amp,
        persistent_workers=(NUM_WORKERS > 0),
        collate_fn=collator,
    )

    y_train_np = train_df["label_id"].to_numpy()
    cls_w = compute_class_weight("balanced", classes=np.unique(y_train_np), y=y_train_np)
    class_weights = torch.tensor(cls_w, dtype=torch.float32, device=device)

    model = MultimodalFakeNewsNet(
        meta_dim=int(meta["meta_dim"]),
        num_classes=len(class_names),
        text_model_name=TEXT_MODEL_NAME,
        freeze_text_layers=FREEZE_TEXT_LAYERS,
        backbone_name=BACKBONE_NAME,
        pretrained=True,
        freeze_vision=FREEZE_VISION,
        activation_name=ACTIVATION_NAME,
        dropout=DROPOUT,
        meta_dropout_p=META_DROPOUT_P,
    ).to(device)

    # Tách 3 nhóm Learning Rate: Text Backbone (nhỏ nhất) / Vision Backbone / Fusion Head
    text_params = [
        p for n, p in model.named_parameters()
        if n.startswith("text_encoder.backbone.") and p.requires_grad
    ]
    vision_params = [
        p for n, p in model.named_parameters()
        if n.startswith("image_backbone.") and p.requires_grad
    ]
    head_params = [
        p for n, p in model.named_parameters()
        if not n.startswith("text_encoder.backbone.")
        and not n.startswith("image_backbone.")
        and p.requires_grad
    ]

    param_groups = [{"params": head_params, "lr": HEAD_LR}]
    if vision_params:
        param_groups.append({"params": vision_params, "lr": VISION_LR})
    if text_params:
        param_groups.append({"params": text_params, "lr": TEXT_LR})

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
    best_model_path = MODELS_DIR / "best_multilingual_model.pth"

    print("\n--- BẮT ĐẦU HUẤN LUYỆN MULTIMODAL FAKE NEWS (ANH + VIỆT) ---")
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
                    "meta_dim": int(meta["meta_dim"]),
                    "num_classes": len(class_names),
                    "class_names": class_names,
                    "text_col": text_col,
                    "meta_cols": meta_cols,
                    "text_model_name": TEXT_MODEL_NAME,
                    "freeze_text_layers": FREEZE_TEXT_LAYERS,
                    "backbone_name": BACKBONE_NAME,
                    "activation_name": ACTIVATION_NAME,
                    "loss_name": LOSS_NAME,
                    "dropout": float(DROPOUT),
                    "meta_dropout_p": float(META_DROPOUT_P),
                    "max_seq_len": MAX_SEQ_LEN,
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

    with open(REPORTS_DIR / "history_multilingual.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Lưu đồng bộ preprocessor.pkl vào models/ để phục vụ suy luận
    joblib.dump(meta, MODELS_DIR / "preprocessor.pkl")
    print(f"\n[DONE] Đã lưu mô hình tốt nhất tại: {best_model_path}")


if __name__ == "__main__":
    train()