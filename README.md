# Môn Thị giác máy tính (Computer Vision) — Nhóm 04

Repository lưu trữ mã nguồn, notebook huấn luyện/đánh giá và website demo cho đồ án **Phát hiện và nhận diện chữ tiếng Việt trong ảnh cảnh thực tế (VinText)** cùng các bài thực hành trên lớp.

## Kết quả chính trên tập test VinText (500 ảnh)

| Hệ thống | Nhóm phương pháp | Det F1 (%) | Rec Word Acc (%) | E2E F1 (%) | Thiết bị đo tốc độ |
|---|---|---:|---:|---:|---|
| MSER + HOG + SVM (v2) | Truyền thống | 26.42 | 29.57 | 5.84 | CPU (x86_64, 2 lõi) |
| DBNet + VietOCR (v3) | Hiện đại 1 | 84.87 | 81.51 | 70.32 | Tesla T4 |
| YOLOv8-OBB + VietOCR (v3) | Hiện đại 2 | 85.08 | 82.66 | 72.31 | NVIDIA L4 |

*Lưu ý: độ trễ/FPS đo trên các thiết bị khác nhau nên không so trực tiếp tốc độ giữa các dòng.*

## Cấu trúc repository

```text
CV/
├── Du_an/
│   ├── notebooks/             # Toàn bộ notebook xử lý dữ liệu, huấn luyện và đánh giá
│   │   ├── xuly_data.ipynb
│   │   ├── 01_MSER_HOG_SVM.ipynb
│   │   ├── 01_MSER_HOG_SVM_v2.ipynb
│   │   ├── 02_DBNet_VietOCR.ipynb
│   │   ├── 02_DBNet_VietOCR_v3.ipynb
│   │   ├── 03a_YOLOv8_VietOCR.ipynb
│   │   ├── 03b_YOLOv8OBB_VietOCR_FT.ipynb
│   │   └── 03c_YOLOv8OBB_VietOCR_v3.ipynb
│   ├── web/                   # Website demo FastAPI (suy luận cả 3 hệ thống v2/v3)
│   │   ├── app.py
│   │   ├── pipelines/         # common.py, mser_hog_svm.py, dbnet_vietocr.py, yolo_vietocr.py
│   │   ├── static/            # Giao diện HTML/CSS/JS thuần
│   │   └── requirements.txt
│   └── PHIEN_BAN.md           # Lịch sử phiên bản các notebook và phân tích kết quả
├── Thuc_hanh/                 # Bài thực hành trên lớp (Buoi1, Buoi2, Buoi3, Buoi5, Buoi6)
├── requirements.txt
└── requirements-lock.txt
```

## Cài đặt & chạy website demo

1. **Tạo/kích hoạt môi trường ảo và cài thư viện nhẹ:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Cài thư viện học sâu (tùy chọn cho DBNet & YOLOv8-OBB):**
   - GPU Pascal (ví dụ Quadro P1000, `sm_61`) — cài PyTorch CUDA 12.4:
     ```powershell
     .\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
     ```
   - Hoặc bản CPU:
     ```powershell
     .\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
     ```
   - Cài các gói còn lại (`vietocr` cài bằng `--no-deps` do ghim `pillow==10.2.0`):
     ```powershell
     .\.venv\Scripts\python.exe -m pip install ultralytics pyclipper einops gdown
     .\.venv\Scripts\python.exe -m pip install --no-deps vietocr
     ```

3. **Đặt trọng số mô hình (tải từ Google Drive của nhóm):**
   Đặt vào `Du_an/models/` (hoặc giữ nguyên cấu trúc `Du_an/results/<Hệ thống>/v2|v3/` — website tự động dò cả hai nơi):
   - **MSER + HOG + SVM (v2):** `rf_char_filter.joblib`, `svm_character_model.joblib`
   - **DBNet + VietOCR (v3):** `best_dbnet.pth`, `vietocr_dbnet.pth` (hoặc `results/DBNet_VietOCR/v3/vietocr_finetuned.pth`)
   - **YOLOv8-OBB + VietOCR (v3):** `best.pt`, `vietocr_yolo.pth` (hoặc `results/YOLO_VietOCR/v3/vietocr_finetuned.pth`)

   Tùy chọn ảnh mẫu: đặt `VinText.zip` tại `Du_an/data/raw/VinText.zip` để tab Thử nghiệm nạp ảnh mẫu và đối chiếu nhãn đúng.

4. **Chạy website demo:**
   ```powershell
   .\.venv\Scripts\python.exe Du_an/web/app.py
   ```
   Mở `http://127.0.0.1:8000` trên trình duyệt. Website mặc định chạy song song hiển thị cả 3 phương pháp để so sánh trực quan; tab **Kết quả đánh giá** đọc số liệu từ `Du_an/results/<Hệ thống>/v2|v3/metrics_summary.json`.

## Ghi chú về dữ liệu và tài liệu

Theo quy ước dự án và điều khoản không phân phối lại của bộ dữ liệu **VinText (VinAI Research, CVPR 2021)**, repository này **chỉ lưu mã nguồn, notebook và cấu hình**. Dữ liệu gốc/đã xử lý (`Du_an/data/`), trọng số mô hình và kết quả chi tiết (`Du_an/results/`, `Du_an/models/`), tài liệu môn học (`Document/`) và báo cáo Word (`Du_an/report/`) không được lưu trên GitHub.
