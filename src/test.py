from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from model import (
    ExpertRuleEngine,
    MultimodalFakedditNet,
    encode_text,
    extract_engineered_features,
    get_image_transforms,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"
RULE_PATH = BASE_DIR / "rules" / "rule.txt"

st.set_page_config(page_title="Fakeddit Multimodal Detector", layout="wide")


@st.cache_resource
def load_artifacts():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    transform = get_image_transforms(is_train=False)
    rule_engine = ExpertRuleEngine(RULE_PATH)
    return model, meta, cfg, transform, rule_engine, device


def predict_single(model, meta, transform, device, pil_img: Image.Image, row_df: pd.DataFrame):
    row_enriched = extract_engineered_features(row_df, meta["text_col"])
    img_tensor = transform(pil_img.convert("RGB")).unsqueeze(0).to(device)
    token_ids = torch.tensor(
        encode_text(row_enriched[meta["text_col"]].iloc[0], meta["vocab"], meta["max_seq_len"]),
        dtype=torch.long,
    ).unsqueeze(0).to(device)

    meta_vec = meta["meta_preprocessor"].transform(row_enriched[meta["meta_cols"]]).astype(np.float32)
    meta_tensor = torch.tensor(meta_vec, device=device)

    with torch.no_grad():
        logits = model(img_tensor, token_ids, meta_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    return meta["class_names"][pred_idx], probs, row_enriched


def render_result(pred_label, probs, class_names, row_enriched, rule_engine):
    confidence = float(np.max(probs)) * 100
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.metric("Kết quả phân loại (AI)", pred_label, f"Độ tin cậy: {confidence:.2f}%")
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
        ax.bar(class_names, probs, color="#2E86AB")
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Xác suất")
        ax.set_title("Xác suất dự đoán theo từng lớp")
        for i, v in enumerate(probs):
            ax.text(i, v + 0.02, f"{v*100:.1f}%", ha="center", fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)


def main():
    st.title("Phát hiện tin giả đa phương thức (Fakeddit - PyTorch)")

    if not (CHECKPOINT_DIR / "best_model.pth").exists():
        st.error("Chưa tìm thấy `checkpoints/best_model.pth`. Hãy chạy `prepare_dataset.py` và `train.py` trước.")
        return

    model, meta, cfg, transform, rule_engine, device = load_artifacts()

    with st.sidebar:
        st.header("Cấu hình mô hình")
        if device.type == "cuda":
            st.success(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            st.info("Thiết bị: CPU")
        st.write(f"**Backbone ảnh:** `{cfg['backbone_name']}`")
        st.write(f"**Hàm kích hoạt:** `{cfg['activation_name']}`")
        st.write(f"**Hàm Loss:** `{cfg['loss_name']}`")
        st.write(f"**Bài toán nhãn:** `{meta['target_col']}` ({', '.join(meta['class_names'])})")

    tab1, tab2 = st.tabs(["Kiểm thử bài đăng mới (Upload ảnh + Tiêu đề)", "Thử ngẫu nhiên từ tập Test"])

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
            title_input = st.text_area("Tiêu đề bài đăng (Tiếng Anh theo Fakeddit)", height=90)
            row_data = {meta["text_col"]: title_input}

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
                pred_label, probs, row_enriched = predict_single(
                    model, meta, transform, device, pil_img, pd.DataFrame([row_data])
                )
                render_result(pred_label, probs, meta["class_names"], row_enriched, rule_engine)

    # ================= TAB 2: BỐC NGẪU NHIÊN TỪ TẬP TEST =================
    with tab2:
        test_csv = DATA_DIR / "test.csv"
        if not test_csv.exists():
            st.info("Chưa có file `data/processed/test.csv`.")
        else:
            if st.button("Lấy ngẫu nhiên 1 mẫu từ tập Test"):
                test_df = pd.read_csv(test_csv)
                sample = test_df.sample(1).iloc[0]
                true_label = meta["class_names"][int(sample["label_id"])]
                pil_img = Image.open(BASE_DIR / sample["rel_image_path"]).convert("RGB")

                c_left, c_right = st.columns([1, 1.5])
                with c_left:
                    st.image(pil_img, caption=f"Nhãn thực tế: {true_label}", use_container_width=True)
                with c_right:
                    st.markdown(f"**Tiêu đề:** {sample[meta['text_col']]}")
                    st.markdown(f"**Nhãn thực tế (Ground Truth):** `{true_label}`")
                    pred_label, probs, row_enriched = predict_single(
                        model, meta, transform, device, pil_img, pd.DataFrame([sample])
                    )
                    render_result(pred_label, probs, meta["class_names"], row_enriched, rule_engine)


if __name__ == "__main__":
    main()