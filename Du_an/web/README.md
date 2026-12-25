# Website demo — Nhóm 04

Tải ảnh lên hoặc chọn ảnh mẫu VinText, chạy một hoặc cả ba hệ thống (**MSER + HOG + SVM v2**, **DBNet + VietOCR v3**, **YOLOv8-OBB + VietOCR v3**), xem hộp chữ và chữ đọc được đặt cạnh nhau. Tab **Kết quả đánh giá** đọc `metrics_summary.json` trực tiếp từ `Du_an/results/`.

## Chạy

```bash
.venv/Scripts/python.exe Du_an/web/app.py      # chạy từ thư mục gốc repo
```

Mở http://127.0.0.1:8000. Biến môi trường tùy chọn: `DEMO_PORT`, `DEMO_HOST` (đặt `0.0.0.0` để máy khác trong mạng LAN truy cập được), `DEMO_DEVICE` (`cpu` hoặc `cuda:0`, mặc định tự nhận CUDA nếu có), `DEMO_MAX_SIDE` (mặc định 2000 px).

## Trọng số mô hình

Website tự động ưu tiên nạp từ `Du_an/models/`; nếu không có sẽ nạp trực tiếp từ thư mục kết quả mới nhất trong `Du_an/results/`:

| Phương pháp | Đường dẫn mặc định trong `Du_an/results/` | Tên tùy chọn trong `Du_an/models/` |
|---|---|---|
| MSER + HOG + SVM (v2) | `MSER_HOG_SVM/v2/rf_char_filter.joblib` &amp; `svm_character_model.joblib` | `rf_char_filter.joblib` &amp; `svm_character_model.joblib` |
| DBNet + VietOCR (v3) | `DBNet_VietOCR/v3/best_dbnet.pth` &amp; `vietocr_finetuned.pth` | `best_dbnet.pth` &amp; `vietocr_dbnet.pth` |
| YOLOv8-OBB + VietOCR (v3) | `YOLO_VietOCR/v3/best.pt` &amp; `vietocr_finetuned.pth` | `best.pt` &amp; `vietocr_yolo.pth` |

## Cài thư viện cho GPU Pascal (Quadro P1000)

```bash
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install ultralytics pyclipper einops gdown
.\.venv\Scripts\python.exe -m pip install --no-deps vietocr
```

## Cấu trúc

- `app.py`: API FastAPI (`/api/methods`, `/api/samples`, `/api/predict`, `/api/metrics`) và phục vụ giao diện.
- `pipelines/`: mỗi phương pháp một file. Tham số và thuật toán chép từ notebook v2/v3 tương ứng.
- `static/`: giao diện HTML/CSS/JS thuần, không cần build.

Ảnh mẫu đọc thẳng từ `data/raw/VinText.zip` (không giải nén, không commit). Nhãn VinText khớp với ảnh **chưa** xoay theo EXIF, nên ảnh mẫu được đọc với `IMREAD_IGNORE_ORIENTATION`. Ảnh người dùng tải lên thì được xoay theo EXIF để đúng chiều như khi hiển thị trên trình duyệt.
