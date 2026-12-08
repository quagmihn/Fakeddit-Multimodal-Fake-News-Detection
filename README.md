# Fakeddit Multimodal Fake News Detection (PyTorch)

Hệ thống phát hiện tin giả đa phương thức (Multimodal) kết hợp **Hình ảnh**, **Tiêu đề văn bản**, **Metadata bài đăng** và **Hệ luật chuyên gia (`rule.txt`)** trên bộ dữ liệu **Fakeddit 100K Balanced Multimodal**. Dự án được tối ưu để huấn luyện ổn định trên phần cứng tầm trung (GPU 6GB VRAM, 12GB RAM) và đi kèm giao diện kiểm thử trực quan bằng Streamlit.

## Tính năng chính

* **Kiến trúc Multimodal Fusion (`model.py`):**
  * **Nhánh Ảnh:** MobileNetV3-Small hoặc ResNet18 pretrained (ImageNet).
  * **Nhánh Văn bản:** Embedding + BiGRU + Attention Pooling.
  * **Nhánh Metadata:** MLP xử lý các đặc trưng tương tác (`score`, `num_comments`, `upvote_ratio`, `subreddit`, `domain`) và đặc trưng ngôn ngữ trích xuất từ tiêu đề.
  * **Gated Fusion:** Kết hợp 3 nhánh thông qua cơ chế cổng trọng số trước khi phân lớp.
* **Tối ưu bộ nhớ phần cứng:**
  * **Lazy Image Loading:** Chỉ nạp ảnh theo từng batch khi huấn luyện thay vì đưa toàn bộ 100.000 ảnh vào RAM.
  * **AMP FP16 & Gradient Accumulation:** Giảm tiêu thụ VRAM xuống ~2.0–3.0 GB (chạy tốt trên RTX 3050 6GB).
* **Tích hợp Luật chuyên gia (`rules/rule.txt`):** Tăng trọng số mẫu huấn luyện khớp luật và hiển thị cảnh báo đối chiếu cùng dự đoán AI khi suy luận.
* **Đánh giá & Trực quan hóa đầy đủ:** Tự động vẽ biểu đồ EDA, phân tích độ quan trọng đặc trưng, so sánh hàm Activation/Loss, Learning Curves, Confusion Matrix và chẩn đoán Overfitting/Underfitting.
* **Giao diện Web (`test.py`):** Tải ảnh + nhập tiêu đề mới hoặc lấy mẫu ngẫu nhiên từ tập Test để kiểm thử bằng Streamlit.

---

## Cấu trúc thư mục

```text
project_fakeddit/
├── data/
│   ├── raw/
│   │   └── fakeddit/             # Chứa dữ liệu giải nén từ Kaggle (không push lên Git)
│   └── processed/                # Tự sinh train.csv, val.csv, test.csv (không push lên Git)
├── rules/
│   └── rule.txt                  # Luật chuyên gia hỗ trợ huấn luyện và kiểm thử
├── checkpoints/                  # Lưu preprocessor.pkl & best_model.pth (không push lên Git)
├── outputs/
│   ├── eda/                      # Biểu đồ phân tích dữ liệu (EDA)
│   ├── eval/                     # Confusion Matrix, Learning Curves
│   └── plots/                    # Biểu đồ so sánh Activation & Loss
├── prepare_dataset.py            # Quét dữ liệu Kaggle, lọc ảnh lỗi, EDA & chia tập
├── model.py                      # Dataset, MultimodalFakedditNet, Loss & ExpertRuleEngine
├── train.py                      # Huấn luyện đa phương thức (AMP FP16 + Early Stopping)
├── eval.py                       # Đánh giá trên tập Test (Acc, F1, Precision, Recall, AUC)
├── compare_functions.py          # Vẽ biểu đồ so sánh các hàm kích hoạt và hàm mất mát
├── test.py                       # Ứng dụng kiểm thử Streamlit
├── requirements.txt              # Danh sách thư viện Python
├── .gitignore
└── README.md
```

---

## Yêu cầu hệ thống

* **Python:** 3.10 trở lên (khuyến nghị 3.10 hoặc 3.11)
* **GPU (Khuyến nghị):** NVIDIA hỗ trợ CUDA 12.4 (tối thiểu 4–6GB VRAM) hoặc chạy bằng CPU
* **RAM:** Tối thiểu 8–12GB
* **Ổ cứng trống:** ~10–15GB để chứa và giải nén bộ dữ liệu Fakeddit

---

## Hướng dẫn cài đặt môi trường ảo (`.venv`)

### Bước 1: Clone dự án

```bash
git clone https://github.com/quagmihn/Fakeddit-Multimodal-Fake-News-Detection.git
cd Fakeddit-Multimodal-Fake-News-Detection
```

### Bước 2: Tạo môi trường ảo `.venv`

```bash
python -m venv .venv
```

*(Trên Linux/macOS, nếu lệnh `python` không khả dụng, hãy thay bằng `python3 -m venv .venv`).*

### Bước 3: Kích hoạt môi trường ảo `.venv`

Chọn lệnh tương ứng với hệ điều hành và terminal bạn đang dùng:

* **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
  > **Lưu ý:** Nếu PowerShell báo lỗi chặn thực thi script (`ExecutionPolicy`), chạy lệnh sau một lần rồi kích hoạt lại:
  > ```powershell
  > Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
  > ```

* **Windows (Command Prompt - CMD):**
  ```cmd
  .venv\Scripts\activate.bat
  ```

* **Linux / macOS (Bash / Zsh):**
  ```bash
  source .venv/bin/activate
  ```

Khi kích hoạt thành công, dấu nhắc dòng lệnh sẽ hiển thị tiền tố `(.venv)`.

### Bước 4: Cài đặt thư viện

1. Cập nhật `pip` lên phiên bản mới nhất:
   ```bash
   python -m pip install --upgrade pip
   ```

2. Cài đặt **PyTorch & Torchvision**:
   * **Bản có GPU NVIDIA (CUDA 12.6 - khuyến nghị cho RTX 3050 trở lên):**
     ```bash
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
     ```
   * **Hoặc bản chỉ dùng CPU (nếu máy không có GPU NVIDIA):**
     ```bash
     pip install torch torchvision
     ```

3. Cài đặt các thư viện còn lại trong `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

4. Kiểm tra nhanh PyTorch đã nhận GPU chưa:
   ```bash
   python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available())"
   ```

---

## Chuẩn bị dữ liệu (Dataset)

1. Tải bộ dữ liệu từ Kaggle: [Fakeddit 100K Balanced Multimodal](https://www.kaggle.com/datasets/hodaatef/fakeddit-100k-balanced-multimodal)
2. Giải nén toàn bộ thư mục ảnh và file `.csv`/`.tsv` vào đúng đường dẫn:
   ```text
   data/raw/fakeddit/
   ```

---

## Hướng dẫn chạy toàn bộ quy trình

Đảm bảo môi trường ảo `(.venv)` đang được kích hoạt trước khi chạy các lệnh sau:

### 1. Tiền xử lý dữ liệu & Vẽ biểu đồ EDA
```bash
python prepare_dataset.py
```
* **Tùy chỉnh nhanh trong `prepare_dataset.py`:**
  * `TARGET_COL`: chọn `"2_way_label"` (Fake/Real), `"3_way_label"` hoặc `"6_way_label"`.
  * `MAX_SAMPLES`: mặc định `20000` để thử nghiệm nhanh; đổi thành `None` để huấn luyện toàn bộ 100.000 mẫu.

### 2. So sánh các hàm Activation & Loss (Tùy chọn)
```bash
python compare_functions.py
```
Biểu đồ kết quả lưu tại `outputs/plots/`.

### 3. Huấn luyện mô hình Multimodal
```bash
python train.py
```
Trọng số tốt nhất được lưu tự động tại `checkpoints/best_model.pth`, lịch sử huấn luyện lưu tại `outputs/history.json`.

### 4. Đánh giá trên tập Test
```bash
python eval.py
```
In các chỉ số `Loss`, `Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, chẩn đoán `Overfitting/Underfitting` và lưu `confusion_matrix.png`, `learning_curves.png` vào `outputs/eval/`.

### 5. Chạy giao diện kiểm thử Streamlit
```bash
streamlit run test.py
```
Mở trình duyệt theo địa chỉ hiển thị trên terminal (mặc định `http://localhost:8501`).

---

## Tắt môi trường ảo sau khi hoàn tất

```bash
deactivate
```