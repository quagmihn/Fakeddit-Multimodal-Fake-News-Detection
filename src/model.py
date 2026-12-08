import os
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
from transformers import AutoModel, AutoTokenizer

os.environ["TOKENIZERS_PARALLELISM"] = "false"
ImageFile.LOAD_TRUNCATED_IMAGES = True

IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_TEXT_MODEL = "intfloat/multilingual-e5-small"


# ================= 1. ĐẶC TRƯNG NGÔN NGỮ CHUẨN UNICODE (ANH & VIỆT) =================
def _unicode_upper_ratio(text: str) -> float:
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return 0.0
    upper_chars = sum(1 for ch in alpha_chars if ch.isupper())
    return float(upper_chars) / float(len(alpha_chars))


def extract_engineered_features(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Trích xuất đặc trưng văn bản chuẩn Unicode cho cả tiếng Anh và tiếng Việt."""
    out = df.copy()
    titles = out[text_col].fillna("").astype(str)

    out["title_len"] = titles.str.len().astype(np.float32)
    out["word_count"] = titles.str.split().str.len().astype(np.float32)
    out["excl_count"] = titles.str.count(r"!").astype(np.float32)
    out["quest_count"] = titles.str.count(r"\?").astype(np.float32)
    out["digit_count"] = titles.str.count(r"\d").astype(np.float32)
    out["upper_ratio"] = titles.map(_unicode_upper_ratio).astype(np.float32)
    return out


def format_e5_text(text: str, prefix: str = "passage: ") -> str:
    cleaned = " ".join(str(text).strip().split())
    if not cleaned:
        return f"{prefix}[empty]"
    return f"{prefix}{cleaned}"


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


# ================= 2. DATASET & COLLATOR ĐA NGÔN NGỮ =================
class FakedditMultimodalDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        base_dir: Path,
        meta_array: np.ndarray,
        text_col: str,
        image_col: str = "rel_image_path",
        label_col: str = "label_id",
        is_train: bool = True,
        sample_weights: Optional[np.ndarray] = None,
        has_metadata: Optional[np.ndarray] = None,
    ):
        self.base_dir = Path(base_dir)
        self.transform = get_image_transforms(is_train=is_train)

        self.image_paths = df[image_col].astype(str).tolist()
        self.texts = df[text_col].fillna("").astype(str).tolist()
        self.meta_array = meta_array.astype(np.float32)
        self.labels = (
            df[label_col].astype(np.int64).to_numpy()
            if label_col in df.columns
            else np.zeros(len(df), dtype=np.int64)
        )
        self.weights = (
            sample_weights.astype(np.float32)
            if sample_weights is not None
            else np.ones(len(df), dtype=np.float32)
        )
        self.has_metadata = (
            has_metadata.astype(np.float32)
            if has_metadata is not None
            else np.ones(len(df), dtype=np.float32)
        )

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        img_path = Path(self.image_paths[idx])
        if not img_path.is_absolute():
            img_path = self.base_dir / img_path

        try:
            with Image.open(img_path) as img:
                img_tensor = self.transform(img.convert("RGB"))
        except Exception:
            img_tensor = torch.zeros((3, IMG_SIZE, IMG_SIZE), dtype=torch.float32)

        return (
            img_tensor,
            self.texts[idx],
            torch.tensor(self.meta_array[idx], dtype=torch.float32),
            torch.tensor(self.has_metadata[idx], dtype=torch.float32),
            torch.tensor(self.labels[idx], dtype=torch.long),
            torch.tensor(self.weights[idx], dtype=torch.float32),
        )


class MultimodalCollator:
    """Tokenize theo batch với dynamic padding (nhanh hơn và tương thích tốt với DataLoader)."""

    def __init__(self, tokenizer_name: str = DEFAULT_TEXT_MODEL, max_len: int = 64):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_len = max_len

    def __call__(self, batch):
        imgs, texts, metas, meta_masks, labels, weights = zip(*batch)
        formatted_texts = [format_e5_text(t, prefix="passage: ") for t in texts]
        enc = self.tokenizer(
            formatted_texts,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        )
        return (
            torch.stack(imgs, dim=0),
            enc["input_ids"],
            enc["attention_mask"],
            torch.stack(metas, dim=0),
            torch.stack(meta_masks, dim=0).unsqueeze(1),  # (B, 1)
            torch.stack(labels, dim=0),
            torch.stack(weights, dim=0),
        )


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


# ================= 4. KIẾN TRÚC ĐA PHƯƠNG THỨC SONG NGỮ ANH-VIỆT =================
class MultilingualTextEncoder(nn.Module):
    """Encoder văn bản song ngữ Anh-Việt dựa trên intfloat/multilingual-e5-small."""

    def __init__(
        self,
        model_name: str = DEFAULT_TEXT_MODEL,
        out_dim: int = 256,
        freeze_layers: int = 9,
        activation_name: str = "gelu",
        dropout: float = 0.25,
    ):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        self.raw_dim = hidden_size

        # Đóng băng embedding và các lớp đầu để giữ nguyên căn chỉnh ngữ nghĩa Anh-Việt
        if freeze_layers > 0:
            for param in self.backbone.embeddings.parameters():
                param.requires_grad = False
            if hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
                for layer in self.backbone.encoder.layer[:freeze_layers]:
                    for param in layer.parameters():
                        param.requires_grad = False

        self.proj = nn.Sequential(
            nn.Linear(hidden_size, out_dim),
            nn.LayerNorm(out_dim),
            get_activation(activation_name),
            nn.Dropout(dropout),
        )

    def _mean_pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # Chuyển sang FP32 trước khi chia để tránh tràn/triệt tiêu số dưới AMP FP16
        mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        summed = torch.sum(last_hidden.float() * mask, dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return F.normalize(summed / counts, p=2, dim=1)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        semantic_emb = self._mean_pool(outputs.last_hidden_state, attention_mask)
        proj_feat = self.proj(semantic_emb.to(outputs.last_hidden_state.dtype))
        return proj_feat, semantic_emb


class MultimodalFakeNewsNet(nn.Module):
    """
    Kết hợp 3 nhánh:
      1. Ảnh (ResNet18 / MobileNetV3)
      2. Tiêu đề đa ngôn ngữ Anh-Việt (Multilingual-E5-Small)
      3. Metadata (có Metadata Modality Dropout để không phụ thuộc Reddit)
    """

    def __init__(
        self,
        meta_dim: int,
        num_classes: int = 2,
        text_model_name: str = DEFAULT_TEXT_MODEL,
        freeze_text_layers: int = 9,
        backbone_name: str = "resnet18",
        pretrained: bool = True,
        freeze_vision: bool = False,
        activation_name: str = "gelu",
        dropout: float = 0.30,
        meta_dropout_p: float = 0.50,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.text_model_name = text_model_name
        self.meta_dropout_p = meta_dropout_p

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

        if freeze_vision:
            for param in self.image_backbone.parameters():
                param.requires_grad = False

        img_out_dim = 256
        self.image_proj = nn.Sequential(
            nn.Linear(img_in_features, img_out_dim),
            nn.LayerNorm(img_out_dim),
            get_activation(activation_name),
            nn.Dropout(dropout),
        )

        # --- Nhánh 2: Văn bản song ngữ ---
        txt_out_dim = 256
        self.text_encoder = MultilingualTextEncoder(
            model_name=text_model_name,
            out_dim=txt_out_dim,
            freeze_layers=freeze_text_layers,
            activation_name=activation_name,
            dropout=dropout,
        )

        # --- Nhánh 3: Metadata (tùy chọn) ---
        meta_out_dim = 64
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.LayerNorm(64),
            get_activation(activation_name),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, meta_out_dim),
            nn.LayerNorm(meta_out_dim),
            get_activation(activation_name),
        )

        # Khối nén đặc trưng Nội dung (Ảnh + Chữ, độc lập metadata) phục vụ FAISS
        content_dim = img_out_dim + txt_out_dim
        self.content_embed_dim = 256
        self.content_proj = nn.Sequential(
            nn.Linear(content_dim, self.content_embed_dim),
            nn.LayerNorm(self.content_embed_dim),
            get_activation(activation_name),
        )
        self.faiss_dim = self.text_encoder.raw_dim + self.content_embed_dim  # 384 + 256 = 640

        # Khối phân loại cuối (Nội dung + Metadata + Cờ hiện diện metadata)
        fusion_in_dim = self.content_embed_dim + meta_out_dim + 1
        self.fusion_gate = nn.Sequential(
            nn.Linear(fusion_in_dim, fusion_in_dim),
            nn.Sigmoid(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_in_dim, 256),
            nn.LayerNorm(256),
            get_activation(activation_name),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            get_activation(activation_name),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def encode_content(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_feat = self.image_proj(self.image_backbone(images))
        txt_feat, semantic_emb = self.text_encoder(input_ids, attention_mask)
        content_feat = self.content_proj(torch.cat([img_feat, txt_feat], dim=1))
        return content_feat, semantic_emb

    def extract_faiss_embedding(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        text_weight: float = 0.70,
    ) -> torch.Tensor:
        """
        Tạo vector chuẩn hóa L2 (640 chiều) cho FAISS:
        Kết hợp 70% ngữ nghĩa E5 song ngữ + 30% đặc trưng đa phương thức (Ảnh + Chữ).
        Giúp tra cứu tốt cả tin tiếng Việt lẫn tiếng Anh mà không phụ thuộc metadata Reddit.
        """
        content_feat, semantic_emb = self.encode_content(images, input_ids, attention_mask)
        content_norm = F.normalize(content_feat.float(), p=2, dim=1)
        semantic_norm = F.normalize(semantic_emb.float(), p=2, dim=1)
        combined = torch.cat(
            [text_weight * semantic_norm, (1.0 - text_weight) * content_norm], dim=1
        )
        return F.normalize(combined, p=2, dim=1)

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        meta_x: Optional[torch.Tensor] = None,
        meta_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        content_feat, _ = self.encode_content(images, input_ids, attention_mask)
        batch_size = images.size(0)
        device = images.device
        dtype = content_feat.dtype

        if meta_x is None:
            meta_feat = torch.zeros((batch_size, 64), device=device, dtype=dtype)
            active_mask = torch.zeros((batch_size, 1), device=device, dtype=dtype)
        else:
            meta_feat = self.meta_encoder(meta_x)
            if meta_mask is None:
                active_mask = torch.ones((batch_size, 1), device=device, dtype=dtype)
            else:
                active_mask = meta_mask.to(device=device, dtype=dtype)

            # Metadata Modality Dropout khi huấn luyện: ép mạng học giỏi từ Ảnh + Chữ
            if self.training and self.meta_dropout_p > 0.0:
                keep = (
                    torch.rand((batch_size, 1), device=device) >= self.meta_dropout_p
                ).to(dtype)
                active_mask = active_mask * keep

            meta_feat = meta_feat * active_mask

        fused = torch.cat([content_feat, meta_feat, active_mask], dim=1)
        gated = fused * self.fusion_gate(fused)
        return self.classifier(gated)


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
                mask = df.eval(rule["condition"]).fillna(False).to_numpy(dtype=bool)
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
                res = row_df.eval(rule["condition"]).iloc[0]
                if pd.notna(res) and bool(res):
                    triggered.append(rule)
            except Exception:
                continue
        return triggered