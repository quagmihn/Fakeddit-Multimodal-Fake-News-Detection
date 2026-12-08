import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import models, transforms

# Cho phép đọc ảnh JPEG bị cắt cụt nhẹ thay vì crash giữa chừng
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ================= 1. TIỀN XỬ LÝ VĂN BẢN & ĐẶC TRƯNG CHUNG =================
def tokenize_text(text: str) -> List[str]:
    if not isinstance(text, str):
        return []
    text = text.lower().strip()
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text)


def encode_text(text: str, vocab: Dict[str, int], max_len: int = 32) -> np.ndarray:
    tokens = tokenize_text(text)[:max_len]
    unk_id = vocab.get("<UNK>", 1)
    pad_id = vocab.get("<PAD>", 0)
    ids = [vocab.get(tok, unk_id) for tok in tokens]
    if len(ids) < max_len:
        ids.extend([pad_id] * (max_len - len(ids)))
    return np.array(ids, dtype=np.int64)


def extract_engineered_features(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Trích xuất thêm các đặc trưng ngôn ngữ phục vụ cả mô hình lẫn luật chuyên gia."""
    out = df.copy()
    titles = out[text_col].fillna("").astype(str)

    out["title_len"] = titles.str.len().astype(np.float32)
    out["word_count"] = titles.str.split().str.len().astype(np.float32)
    out["excl_count"] = titles.str.count(r"!").astype(np.float32)
    out["quest_count"] = titles.str.count(r"\?").astype(np.float32)
    out["digit_count"] = titles.str.count(r"\d").astype(np.float32)

    alpha_counts = titles.str.count(r"[A-Za-z]").replace(0, 1)
    upper_counts = titles.str.count(r"[A-Z]")
    out["upper_ratio"] = (upper_counts / alpha_counts).astype(np.float32)
    return out


def get_image_transforms(is_train: bool = True) -> transforms.Compose:
    if is_train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ================= 2. PYTORCH DATASET (LAZY LOADING CHO 12GB RAM) =================
class FakedditMultimodalDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        base_dir: Path,
        vocab: Dict[str, int],
        meta_array: np.ndarray,
        text_col: str,
        image_col: str = "rel_image_path",
        label_col: str = "label_id",
        max_len: int = 32,
        is_train: bool = True,
        sample_weights: Optional[np.ndarray] = None,
    ):
        self.base_dir = Path(base_dir)
        self.vocab = vocab
        self.max_len = max_len
        self.transform = get_image_transforms(is_train=is_train)

        # Lưu mảng nhẹ trong RAM thay vì giữ cả DataFrame nặng
        self.image_paths = df[image_col].astype(str).tolist()
        self.texts = df[text_col].fillna("").astype(str).tolist()
        self.meta_array = meta_array.astype(np.float32)
        self.labels = df[label_col].astype(np.int64).to_numpy()
        self.weights = (
            sample_weights.astype(np.float32)
            if sample_weights is not None
            else np.ones(len(df), dtype=np.float32)
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img_full_path = self.base_dir / self.image_paths[idx]
        try:
            with Image.open(img_full_path) as img:
                img_rgb = img.convert("RGB")
                img_tensor = self.transform(img_rgb)
        except Exception:
            # Fallback an toàn nếu gặp ảnh hỏng bất ngờ khi train
            img_tensor = torch.zeros((3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)

        token_ids = torch.tensor(
            encode_text(self.texts[idx], self.vocab, self.max_len), dtype=torch.long
        )
        meta_tensor = torch.tensor(self.meta_array[idx], dtype=torch.float32)
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)
        weight_tensor = torch.tensor(self.weights[idx], dtype=torch.float32)
        return img_tensor, token_ids, meta_tensor, label_tensor, weight_tensor


# ================= 3. HÀM KÍCH HOẠT & HÀM LOSS =================
def get_activation(name: str) -> nn.Module:
    name = name.lower().strip()
    activations = {
        "relu": nn.ReLU(inplace=True),
        "leaky_relu": nn.LeakyReLU(negative_slope=0.1, inplace=True),
        "gelu": nn.GELU(),
        "silu": nn.SiLU(inplace=True),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
    }
    if name not in activations:
        raise ValueError(f"Hàm kích hoạt '{name}' chưa hỗ trợ: {list(activations.keys())}")
    return activations[name]


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        if self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


def get_loss_function(
    name: str,
    class_weights: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
    label_smoothing: float = 0.1,
    reduction: str = "mean",
) -> nn.Module:
    name = name.lower().strip()
    if name == "cross_entropy":
        return nn.CrossEntropyLoss(weight=class_weights, reduction=reduction)
    if name == "label_smoothing":
        return nn.CrossEntropyLoss(
            weight=class_weights, label_smoothing=label_smoothing, reduction=reduction
        )
    if name == "focal":
        return FocalLoss(gamma=gamma, weight=class_weights, reduction=reduction)
    raise ValueError(f"Hàm loss '{name}' chưa hỗ trợ: cross_entropy, label_smoothing, focal")


# ================= 4. KIẾN TRÚC MẠNG ĐA PHƯƠNG THỨC (MULTIMODAL NET) =================
class TextAttentionEncoder(nn.Module):
    """Nhánh văn bản gọn nhẹ: Embedding + BiGRU + Attention Pooling (an toàn với AMP FP16)."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        out_dim: int = 128,
        activation_name: str = "gelu",
        dropout: float = 0.25,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            embed_dim,
            hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.attn_score = nn.Linear(hidden_dim * 2, 1)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, out_dim),
            nn.BatchNorm1d(out_dim),
            get_activation(activation_name),
            nn.Dropout(dropout),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        mask = token_ids != 0  # (B, L)
        emb = self.embedding(token_ids)
        gru_out, _ = self.gru(emb)  # (B, L, 2H)

        scores = self.attn_score(gru_out).squeeze(-1)  # (B, L)
        # Dùng -1e4 thay vì -1e9 để tránh tràn số NaN khi bật AMP FP16
        scores = scores.masked_fill(~mask, -1e4)
        attn_weights = torch.softmax(scores, dim=1).unsqueeze(-1)

        pooled = torch.sum(gru_out * attn_weights, dim=1)
        return self.proj(pooled)


class MultimodalFakedditNet(nn.Module):
    """Kết hợp 3 nhánh: Ảnh (CNN Pretrained) + Tiêu đề (BiGRU-Attention) + Metadata (MLP)."""

    def __init__(
        self,
        vocab_size: int,
        meta_dim: int,
        num_classes: int,
        backbone_name: str = "mobilenet_v3_small",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        activation_name: str = "gelu",
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone_name = backbone_name

        # --- Nhánh 1: Ảnh ---
        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.image_backbone = models.resnet18(weights=weights)
            img_in_features = self.image_backbone.fc.in_features
            self.image_backbone.fc = nn.Identity()
        else:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.image_backbone = models.mobilenet_v3_small(weights=weights)
            img_in_features = self.image_backbone.classifier[0].in_features
            self.image_backbone.classifier = nn.Identity()

        if freeze_backbone:
            for param in self.image_backbone.parameters():
                param.requires_grad = False

        img_out_dim = 192
        self.image_proj = nn.Sequential(
            nn.Linear(img_in_features, img_out_dim),
            nn.BatchNorm1d(img_out_dim),
            get_activation(activation_name),
            nn.Dropout(dropout),
        )

        # --- Nhánh 2: Văn bản (Tiêu đề) ---
        txt_out_dim = 128
        self.text_encoder = TextAttentionEncoder(
            vocab_size=vocab_size,
            embed_dim=128,
            hidden_dim=128,
            out_dim=txt_out_dim,
            activation_name=activation_name,
            dropout=dropout,
        )

        # --- Nhánh 3: Metadata bảng + Đặc trưng ngôn ngữ ---
        meta_out_dim = 64
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.BatchNorm1d(64),
            get_activation(activation_name),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, meta_out_dim),
            nn.BatchNorm1d(meta_out_dim),
            get_activation(activation_name),
        )

        # --- Khối trộn đa phương thức (Multimodal Fusion Head) ---
        fusion_in_dim = img_out_dim + txt_out_dim + meta_out_dim
        self.fusion_gate = nn.Sequential(
            nn.Linear(fusion_in_dim, fusion_in_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_in_dim, 256),
            nn.BatchNorm1d(256),
            get_activation(activation_name),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            get_activation(activation_name),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(
        self, images: torch.Tensor, token_ids: torch.Tensor, meta_x: torch.Tensor
    ) -> torch.Tensor:
        img_feat = self.image_proj(self.image_backbone(images))
        txt_feat = self.text_encoder(token_ids)
        meta_feat = self.meta_encoder(meta_x)

        fused = torch.cat([img_feat, txt_feat, meta_feat], dim=1)
        gated_fused = fused * self.fusion_gate(fused)
        return self.classifier(gated_fused)


# ================= 5. LUẬT CHUYÊN GIA (rule.txt) =================
class ExpertRuleEngine:
    def __init__(self, rule_path: Path):
        self.rule_path = Path(rule_path)
        self.rules: List[Dict] = []
        self._load_rules()

    def _load_rules(self) -> None:
        if not self.rule_path.exists():
            print(f"[WARN] Không tìm thấy file luật chuyên gia: {self.rule_path}")
            return
        with open(self.rule_path, "r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = [p.strip() for p in line.split("|")]
                if len(parts) < 3:
                    print(f"[WARN] Bỏ qua dòng {line_no} trong rule.txt do sai định dạng.")
                    continue
                self.rules.append({
                    "condition": parts[0],
                    "target_label": parts[1],
                    "weight": float(parts[2]),
                    "description": parts[3] if len(parts) > 3 else parts[0],
                })
        print(f"[INFO] Đã nạp {len(self.rules)} luật chuyên gia từ: {self.rule_path}")

    def compute_sample_weights(
        self, df: pd.DataFrame, y_true: np.ndarray, class_names: List[str]
    ) -> Tuple[np.ndarray, int]:
        weights = np.ones(len(df), dtype=np.float32)
        matched_count = 0
        lower_map = {c.lower(): idx for idx, c in enumerate(class_names)}

        for rule in self.rules:
            try:
                mask = df.eval(rule["condition"]).to_numpy(dtype=bool)
                if not mask.any():
                    continue
                target_key = rule["target_label"].lower()
                if target_key in lower_map:
                    cls_idx = lower_map[target_key]
                    agree_mask = mask & (y_true == cls_idx)
                    weights[agree_mask] = np.maximum(weights[agree_mask], rule["weight"])
                    matched_count += int(agree_mask.sum())
            except Exception as exc:
                print(f"[WARN] Không áp dụng được luật '{rule['condition']}': {exc}")
        return weights, matched_count

    def evaluate_row(self, row_df: pd.DataFrame) -> List[Dict]:
        triggered = []
        for rule in self.rules:
            try:
                if bool(row_df.eval(rule["condition"]).iloc[0]):
                    triggered.append(rule)
            except Exception:
                continue
        return triggered