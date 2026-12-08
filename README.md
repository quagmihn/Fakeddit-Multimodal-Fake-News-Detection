# Multimodal Fake News Detection (Anh – Việt, PyTorch + FAISS)

Hệ thống phát hiện tin giả đa phương thức (Multimodal) kết hợp **Hình ảnh**, **Văn bản song ngữ Anh–Việt (`multilingual-e5-small`)**, **Metadata bài đăng**, **Hệ luật chuyên gia (`rules/rule.txt`)** và **Tra cứu tương đồng FAISS**. Mô hình được huấn luyện trên bộ dữ liệu **Fakeddit 100K Balanced Multimodal** (tối ưu cho GPU 6GB VRAM, 12GB RAM) và đạt độ chính xác **96.43%** (`ROC-AUC = 0.9959`) trên tập Test.

---

## Kết quả đánh giá mô hình (`src/eval.py`)

Đánh giá trên **3.000 mẫu** tập Test (cấu hình mặc định: `ResNet18` + `intfloat/multilingual-e5-small` + Metadata MLP + `Focal Loss`):

### Chỉ số tổng hợp (Test Set)

| Chỉ số (Metric) | Giá trị |
| :--- | :---: |
| **Test Loss** | `0.0225` |
| **Accuracy** | **96.43%** (`0.9643`) |
| **Precision (Macro)** | `96.42%` (`0.9642`) |
| **Recall (Macro)** | `96.44%` (`0.9644`) |
| **F1-Score (Macro)** | **96.43%** (`0.9643`) |
| **F1-Score (Weighted)** | `96.43%` (`0.9643`) |
| **ROC-AUC** | **0.9959** |

### Báo cáo chi tiết từng lớp

| Lớp | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Fake** | `0.97` | `0.96` | `0.97` | `1,557` |
| **Real** | `0.96` | `0.97` | `0.96` | `1,443` |
| **Accuracy** | — | — | `0.96` | `3,000` |
| **Macro Avg** | `0.96` | `0.96` | `0.96` | `3,000` |
| **Weighted Avg** | `0.96` | `0.96` | `0.96` | `3,000` |

### Chẩn đoán Overfitting / Underfitting

Tại **Epoch tốt nhất (`#4`)**:
* **Train Loss:** `0.0483` | **Val Loss:** `0.0250` *(Lệch: `-0.0233`)*
* **Train Acc:** `92.36%` (`0.9236`) | **Val Acc:** `95.70%` (`0.9570`) *(Lệch: `-0.0334`)*
* **Kết luận:** **GOOD FIT** — Mô hình tổng quát hóa tốt trên tập validation.

| Confusion Matrix | Learning Curves |
| :---: | :---: |
| ![Confusion Matrix](reports/eval/confusion_matrix.png) | ![Learning Curves](reports/eval/learning_curves.png) |

---

## Tính năng & Kiến trúc

* **Kiến trúc Multimodal Song ngữ ([`src/model.py`](src/model.py)):**
  * **Nhánh Ảnh:** `resnet18` (mặc định) hoặc `mobilenet_v3_small` pretrained ImageNet, chiếu về vector 256 chiều.
  * **Nhánh Văn bản (`MultilingualTextEncoder`):** `intfloat/multilingual-e5-small` (đóng băng 9/12 lớp đầu để giữ căn chỉnh ngữ nghĩa Anh–Việt), Mean Pooling FP32 + Projection 256 chiều.
  * **Nhánh Metadata & Đặc trưng ngôn ngữ:** MLP (64 chiều) xử lý `score`, `num_comments`, `upvote_ratio`, `subreddit`, `domain` và đặc trưng Unicode (`title_len`, `word_count`, `excl_count`, `quest_count`, `digit_count`, `upper_ratio`). Hỗ trợ **Metadata Modality Dropout** (`p=0.50`) để mô hình không phụ thuộc vào metadata Reddit khi suy luận tin tức tiếng Việt.
  * **Gated Fusion & FAISS Embedding:** Nén đặc trưng nội dung (Ảnh + Chữ, 256 chiều) để kết hợp với vector ngữ nghĩa E5 (384 chiều) tạo embedding 640 chiều chuẩn hóa L2 phục vụ tra cứu FAISS.
* **Tối ưu phần cứng (RTX 3050 6GB + 12GB RAM):**
  * **Lazy Image Loading (`FakedditMultimodalDataset`)** & **Dynamic Padding (`MultimodalCollator`)**.
  * **AMP FP16 & Gradient Accumulation:** `BATCH_SIZE=16`, `GRAD_ACCUM_STEPS=4` (Effective Batch Size = 64).
* **Luật chuyên gia ([`rules/rule.txt`](rules/rule.txt)) & Tra cứu FAISS ([`src/faiss_manager.py`](src/faiss_manager.py)):**
  * Tăng trọng số mẫu train khớp luật (`ExpertRuleEngine`) và đối chiếu luật khi dự đoán.
  * Xây dựng chỉ mục Cosine Similarity (`models/faiss_store/`) để tìm các bài báo tương đồng đã kiểm chứng.

---

## Cấu trúc thư mục

```text
FakeNews/
├── data/
│   ├── raw/
│   │   └── fakeddit/             # Dữ liệu gốc Kaggle + dataset_info.json
│   └── processed/                # train.csv, val.csv, test.csv sau tiền xử lý
├── models/
│   ├── faiss_store/              # Chỉ mục FAISS (news_faiss.index, news_faiss_meta.csv)
│   ├── best_multilingual_model.pth
│   └── preprocessor.pkl
├── checkpoints/                  # Lưu checkpoint phụ / preprocessor trung gian
├── reports/
│   ├── eval/                     # confusion_matrix.png, learning_curves.png
│   ├── figures/                  # Biểu đồ thống kê phân bố dữ liệu (01..05)
│   └── history_multilingual.json # Lịch sử huấn luyện (Loss, Acc, F1 theo epoch)
├── outputs/
│   ├── eda/                      # Biểu đồ EDA & feature_importance.csv
│   ├── eval/                     # Kết quả đánh giá bổ sung
│   └── plots/                    # activation_comparison.png, loss_comparison.png
├── logs/
│   └── download/                 # Log tải ảnh (train/val/test)
├── rules/
│   └── rule.txt                  # Hệ luật chuyên gia hỗ trợ train & suy luận
├── src/
│   ├── prepare_dataset.py        # Quét dữ liệu, lọc ảnh lỗi, trích xuất đặc trưng & chia tập
│   ├── model.py                  # MultimodalFakeNewsNet, Collator, FocalLoss & ExpertRuleEngine
│   ├── train.py                  # Huấn luyện đa phương thức Anh–Việt (AMP FP16 + Early Stopping)
│   ├── eval.py                   # Đánh giá Test Set, vẽ Confusion Matrix & chẩn đoán fit
│   ├── predict.py                # Pipeline dự đoán CLI (AI + Luật chuyên gia + FAISS)
│   ├── faiss_manager.py          # Xây dựng và truy vấn chỉ mục FAISS
│   └── test.py                   # Giao diện kiểm thử Streamlit
├── scripts/
│   └── compare_functions.py      # So sánh các hàm Activation & Loss
├── quicktest.py                  # Kiểm tra nhanh dữ liệu mẫu từ val.csv
├── requirements.txt              # Danh sách thư viện Python
├── .gitignore
└── README.md
```

---

## Yêu cầu hệ thống & Cài đặt

* **Python:** 3.10 trở lên
* **GPU (Khuyến nghị):** NVIDIA hỗ trợ CUDA (tối thiểu 4–6 GB VRAM) hoặc chạy bằng CPU
* **RAM:** Tối thiểu 8–12 GB

### Cài đặt môi trường ảo (`.venv`)

```bash
git clone https://github.com/quagmihn/Fakeddit-Multimodal-Fake-News-Detection.git
cd Fakeddit-Multimodal-Fake-News-Detection
python -m venv .venv
```

Kích hoạt `.venv`:
* **Linux / macOS:** `source .venv/bin/activate`
* **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
* **Windows (CMD):** `.venv\Scripts\activate.bat`

Cài đặt thư viện:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
```

---

## Hướng dẫn sử dụng

> Chạy các lệnh sau từ **thư mục gốc dự án** khi đã kích hoạt `(.venv)`.

### 1. Chuẩn bị & Tiền xử lý dữ liệu

1. Giải nén bộ dữ liệu [Fakeddit 100K Balanced Multimodal](https://www.kaggle.com/datasets/hodaatef/fakeddit-100k-balanced-multimodal) vào `data/raw/fakeddit/`.
2. Chạy tiền xử lý & tạo biểu đồ EDA:
   ```bash
   python src/prepare_dataset.py
   ```
   *(Tùy chọn kiểm tra nhanh dữ liệu sau xử lý: `python quicktest.py`)*

### 2. So sánh các hàm Activation & Loss (Tùy chọn)

```bash
python scripts/compare_functions.py
```

### 3. Huấn luyện mô hình

```bash
python src/train.py
```

Lưu mô hình tốt nhất tại `models/best_multilingual_model.pth`, `models/preprocessor.pkl` và lịch sử tại `reports/history_multilingual.json`.

### 4. Đánh giá trên tập Test

```bash
python src/eval.py
```

In các chỉ số `Loss`, `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, chẩn đoán fit và lưu `confusion_matrix.png`, `learning_curves.png` vào `reports/eval/`.

### 5. Suy luận & Giao diện kiểm thử

* **Giao diện web Streamlit:**
  ```bash
  streamlit run src/test.py
  ```
* **Dự đoán qua CLI ([`src/predict.py`](src/predict.py)):**
  ```bash
  python src/predict.py --image <duong_dan_anh> --title "<tieu_de_bai_dang>"
  ```
