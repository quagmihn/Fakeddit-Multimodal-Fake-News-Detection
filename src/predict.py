import argparse
from pathlib import Path
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoTokenizer

from faiss_manager import FaissKnowledgeBase
from model import (
    ExpertRuleEngine,
    MultimodalFakeNewsNet,
    extract_engineered_features,
    format_e5_text,
    get_image_transforms,
)


class FakeNewsPredictor:
    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.models_dir = self.base_dir / "models"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        ckpt_path = self.models_dir / "best_multilingual_model.pth"
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.cfg = ckpt["config"]
        self.class_names = self.cfg["class_names"]
        self.text_col = self.cfg["text_col"]
        self.meta_cols = self.cfg["meta_cols"]

        self.meta_bundle = joblib.load(self.models_dir / "preprocessor.pkl")
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["text_model_name"])
        self.transform = get_image_transforms(is_train=False)

        self.model = MultimodalFakeNewsNet(
            meta_dim=self.cfg["meta_dim"],
            num_classes=self.cfg["num_classes"],
            text_model_name=self.cfg["text_model_name"],
            freeze_text_layers=self.cfg["freeze_text_layers"],
            backbone_name=self.cfg["backbone_name"],
            pretrained=False,
            activation_name=self.cfg["activation_name"],
            dropout=self.cfg["dropout"],
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.rule_engine = ExpertRuleEngine(self.base_dir / "rules" / "rule.txt")
        self.faiss_kb = FaissKnowledgeBase(self.models_dir / "faiss_store")
        self.has_faiss = self.faiss_kb.load()

    @torch.no_grad()
    def predict(
        self,
        title: str,
        image_path: Path,
        score: Optional[float] = None,
        num_comments: Optional[float] = None,
        upvote_ratio: Optional[float] = None,
        top_k: int = 5,
    ) -> Dict:
        # 1. Xử lý ảnh
        with Image.open(image_path) as img:
            img_tensor = self.transform(img.convert("RGB")).unsqueeze(0).to(self.device)

        # 2. Xử lý văn bản song ngữ (Anh / Việt)
        enc = self.tokenizer(
            [format_e5_text(title, prefix="passage: ")],
            padding=True,
            truncation=True,
            max_length=self.cfg["max_seq_len"],
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attn_mask = enc["attention_mask"].to(self.device)

        # 3. Xác định có dùng metadata Reddit hay không
        has_social_meta = (
            score is not None and num_comments is not None and upvote_ratio is not None
        )
        row_dict = {
            self.text_col: title,
            "score": score if has_social_meta else np.nan,
            "num_comments": num_comments if has_social_meta else np.nan,
            "upvote_ratio": upvote_ratio if has_social_meta else np.nan,
        }
        row_df = extract_engineered_features(pd.DataFrame([row_dict]), self.text_col)
        triggered_rules = self.rule_engine.evaluate_row(row_df)

        if has_social_meta:
            for col in self.meta_cols:
                if col not in row_df.columns:
                    row_df[col] = 0.0
            meta_np = self.meta_bundle["meta_preprocessor"].transform(
                row_df[self.meta_cols]
            ).astype(np.float32)
            meta_tensor = torch.tensor(meta_np, dtype=torch.float32, device=self.device)
            meta_mask = torch.ones((1, 1), dtype=torch.float32, device=self.device)
        else:
            # Báo điện tử (ZNews, VnExpress, BBC...): bỏ qua hoàn toàn nhánh metadata Reddit
            meta_tensor = None
            meta_mask = None

        # 4. Suy luận mô hình + trích xuất vector FAISS
        logits = self.model(img_tensor, input_ids, attn_mask, meta_tensor, meta_mask)
        model_probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        neighbors = []
        faiss_weight = 0.0
        final_probs = model_probs.copy()

        if self.has_faiss:
            q_emb = self.model.extract_faiss_embedding(
                img_tensor, input_ids, attn_mask
            ).squeeze(0).cpu().numpy()
            neighbors = self.faiss_kb.search(q_emb, top_k=top_k)
            final_probs, faiss_weight = self.faiss_kb.fuse_probabilities(
                model_probs=model_probs,
                neighbors=neighbors,
                num_classes=len(self.class_names),
            )

        pred_idx = int(np.argmax(final_probs))
        return {
            "prediction": self.class_names[pred_idx],
            "confidence": float(final_probs[pred_idx]),
            "final_probs": {
                name: float(p) for name, p in zip(self.class_names, final_probs)
            },
            "model_only_probs": {
                name: float(p) for name, p in zip(self.class_names, model_probs)
            },
            "used_social_metadata": has_social_meta,
            "faiss_weight": faiss_weight,
            "faiss_neighbors": neighbors,
            "triggered_rules": triggered_rules,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Kiểm tra tin giả song ngữ Anh - Việt")
    parser.add_argument("--image", type=str, required=True, help="Đường dẫn ảnh minh họa bài báo")
    parser.add_argument("--title", type=str, required=True, help="Tiêu đề bài báo (Anh hoặc Việt)")
    parser.add_argument("--score", type=float, default=None, help="(Tùy chọn) Điểm upvote Reddit")
    parser.add_argument("--comments", type=float, default=None, help="(Tùy chọn) Số bình luận")
    parser.add_argument("--upvote_ratio", type=float, default=None, help="(Tùy chọn) Tỷ lệ upvote")
    args = parser.parse_args()

    BASE_DIR = Path(__file__).resolve().parent.parent
    predictor = FakeNewsPredictor(BASE_DIR)
    res = predictor.predict(
        title=args.title,
        image_path=Path(args.image),
        score=args.score,
        num_comments=args.comments,
        upvote_ratio=args.upvote_ratio,
    )

    print("\n================ KẾT QUẢ PHÂN TÍCH ================")
    print(f"Dự đoán cuối cùng : {res['prediction']} ({res['confidence'] * 100:.2f}%)")
    print(f"Xác suất gốc (NN) : {res['model_only_probs']}")
    print(f"Xác suất sau FAISS: {res['final_probs']} (Trọng số FAISS: {res['faiss_weight']:.2f})")
    print(f"Dùng metadata MXH : {res['used_social_metadata']}")

    if res["triggered_rules"]:
        print("\nLuật chuyên gia kích hoạt:")
        for r in res["triggered_rules"]:
            print(f"  - [{r['target_label']}] {r['description']}")
    else:
        print("\nLuật chuyên gia kích hoạt: Không có.")

    if res["faiss_neighbors"]:
        print("\nTop bài báo tương đồng trong kho FAISS:")
        for i, nb in enumerate(res["faiss_neighbors"], 1):
            print(
                f"  {i}. [{nb['label_name']} | sim={nb['similarity']:.3f} | {nb['source']}] "
                f"{nb['title'][:90]}"
            )