from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import FakedditMultimodalDataset, MultimodalCollator, MultimodalFakeNewsNet


class FaissKnowledgeBase:
    """Quản lý chỉ mục FAISS (Cosine Similarity) cho kho bài báo đã kiểm chứng Anh & Việt."""

    def __init__(self, index_dir: Path):
        self.index_dir = Path(index_dir)
        self.index_path = self.index_dir / "news_faiss.index"
        self.meta_path = self.index_dir / "news_faiss_meta.csv"
        self.index: Optional[faiss.Index] = None
        self.metadata: Optional[pd.DataFrame] = None

    @torch.no_grad()
    def build_index(
        self,
        model: MultimodalFakeNewsNet,
        csv_paths: List[Path],
        base_dir: Path,
        text_col: str,
        meta_dim: int,
        class_names: List[str],
        device: torch.device,
        max_seq_len: int = 64,
        batch_size: int = 32,
        max_rows_per_file: Optional[int] = None,
    ) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        model.eval()
        collator = MultimodalCollator(
            tokenizer_name=model.text_model_name, max_len=max_seq_len
        )

        dfs = []
        for path in csv_paths:
            if not path.exists():
                print(f"[WARN] Bỏ qua file không tồn tại: {path}")
                continue
            df = pd.read_csv(path)
            if max_rows_per_file is not None and len(df) > max_rows_per_file:
                df = df.sample(n=max_rows_per_file, random_state=42).reset_index(drop=True)
            if "source" not in df.columns:
                df["source"] = path.stem
            dfs.append(df)

        if not dfs:
            raise ValueError("Không có dữ liệu hợp lệ để xây dựng FAISS index.")

        full_df = pd.concat(dfs, ignore_index=True)
        dummy_meta = np.zeros((len(full_df), meta_dim), dtype=np.float32)

        dataset = FakedditMultimodalDataset(
            df=full_df,
            base_dir=base_dir,
            meta_array=dummy_meta,
            text_col=text_col,
            is_train=False,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=2,
            collate_fn=collator,
        )

        all_embeddings = []
        use_amp = device.type == "cuda"
        for imgs, input_ids, attn_mask, _, _, _, _ in tqdm(loader, desc="Indexing FAISS"):
            imgs = imgs.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    emb = model.extract_faiss_embedding(imgs, input_ids, attn_mask)
            else:
                emb = model.extract_faiss_embedding(imgs, input_ids, attn_mask)
            all_embeddings.append(emb.cpu().numpy().astype(np.float32))

        emb_matrix = np.vstack(all_embeddings)
        dim = emb_matrix.shape[1]

        # Inner Product trên vector đã chuẩn hóa L2 == Cosine Similarity
        index = faiss.IndexFlatIP(dim)
        index.add(emb_matrix)
        faiss.write_index(index, str(self.index_path))

        meta_out = pd.DataFrame({
            "title": full_df[text_col].fillna("").astype(str),
            "label_id": full_df["label_id"].astype(int),
            "label_name": [class_names[int(i)] for i in full_df["label_id"]],
            "rel_image_path": full_df["rel_image_path"].astype(str),
            "source": full_df["source"].astype(str),
        })
        meta_out.to_csv(self.meta_path, index=False, encoding="utf-8")

        self.index = index
        self.metadata = meta_out
        print(f"[FAISS] Đã xây dựng xong index gồm {index.ntotal:,} bài ({dim}d) tại {self.index_path}")

    def load(self) -> bool:
        if not (self.index_path.exists() and self.meta_path.exists()):
            return False
        self.index = faiss.read_index(str(self.index_path))
        self.metadata = pd.read_csv(self.meta_path)
        print(f"[FAISS] Đã nạp {self.index.ntotal:,} vector từ {self.index_path}")
        return True

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> List[Dict]:
        if self.index is None or self.metadata is None:
            return []
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        scores, indices = self.index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = self.metadata.iloc[int(idx)]
            results.append({
                "similarity": float(score),
                "title": str(row["title"]),
                "label_id": int(row["label_id"]),
                "label_name": str(row["label_name"]),
                "source": str(row["source"]),
            })
        return results

    @staticmethod
    def fuse_probabilities(
        model_probs: np.ndarray,
        neighbors: List[Dict],
        num_classes: int,
        sim_threshold: float = 0.78,
        max_faiss_weight: float = 0.45,
    ) -> Tuple[np.ndarray, float]:
        """
        Kết hợp xác suất từ mạng nơ-ron và FAISS theo ngưỡng tương đồng:
        - Nếu không có bài nào giống >= sim_threshold -> giữ nguyên 100% dự đoán mô hình.
        - Nếu có bài khớp rất cao (ví dụ 0.90+) -> tăng trọng số tin cậy cho FAISS tối đa 45%.
        """
        valid = [n for n in neighbors if n["similarity"] >= sim_threshold]
        if not valid:
            return model_probs, 0.0

        votes = np.zeros(num_classes, dtype=np.float32)
        for n in valid:
            # Trọng số mũ để ưu tiên bài cực giống
            w = max(n["similarity"] - sim_threshold + 0.05, 1e-4) ** 2
            votes[n["label_id"]] += w

        faiss_probs = votes / votes.sum()
        top_sim = valid[0]["similarity"]
        # Nội suy tuyến tính trọng số FAISS theo độ tương đồng đỉnh
        ratio = min(1.0, (top_sim - sim_threshold) / max(1.0 - sim_threshold, 1e-6))
        faiss_weight = max_faiss_weight * (0.35 + 0.65 * ratio)

        final_probs = (1.0 - faiss_weight) * model_probs + faiss_weight * faiss_probs
        return final_probs, float(faiss_weight)


if __name__ == "__main__":
    # Script chạy nhanh để xây dựng FAISS index sau khi train xong
    BASE_DIR = Path(__file__).resolve().parent.parent
    MODELS_DIR = BASE_DIR / "models"
    DATA_DIR = BASE_DIR / "data" / "processed"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODELS_DIR / "best_multilingual_model.pth", map_location=device)
    cfg = ckpt["config"]

    net = MultimodalFakeNewsNet(
        meta_dim=cfg["meta_dim"],
        num_classes=cfg["num_classes"],
        text_model_name=cfg["text_model_name"],
        freeze_text_layers=cfg["freeze_text_layers"],
        backbone_name=cfg["backbone_name"],
        pretrained=False,
        activation_name=cfg["activation_name"],
        dropout=cfg["dropout"],
    ).to(device)
    net.load_state_dict(ckpt["model_state_dict"])

    kb = FaissKnowledgeBase(MODELS_DIR / "faiss_store")
    # Có thể liệt kê thêm các file CSV tiếng Việt đã xác thực (train_vi.csv, verified_vn_news.csv)
    csv_sources = [
        DATA_DIR / "train.csv",
        DATA_DIR / "train_vi.csv",
        DATA_DIR / "verified_vn_news.csv",
    ]
    kb.build_index(
        model=net,
        csv_paths=csv_sources,
        base_dir=BASE_DIR,
        text_col=cfg["text_col"],
        meta_dim=cfg["meta_dim"],
        class_names=cfg["class_names"],
        device=device,
        max_seq_len=cfg["max_seq_len"],
        batch_size=32,
        max_rows_per_file=50000,  # Giới hạn để tiết kiệm RAM khi xây index
    )