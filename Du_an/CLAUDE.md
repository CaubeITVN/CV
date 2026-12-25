# Du_an/ — Đồ án: Phát hiện và nhận diện chữ trong ảnh (Nhóm 04)

## Đề tài (đã chốt — không hỏi lại)

- **Bài toán:** phát hiện (tứ giác bao từ) + nhận diện (chuỗi ký tự) chữ **tiếng Việt có dấu** trong ảnh cảnh thực tế (biển hiệu, biển báo...).
- **Yêu cầu môn học:** đồ án LUÔN gồm phương pháp truyền thống + phương pháp hiện đại + phần so sánh. Mọi việc (code, báo cáo, đánh giá) phải phục vụ đủ 3 phần này.
- **Ba hệ thống được so sánh** (khớp với báo cáo):
  1. **Truyền thống:** MSER + lọc hình học + gom từ → tách ký tự bằng phép chiếu dọc → HOG + SVM. Chạy trên CPU máy cục bộ.
  2. **Hiện đại 1:** DBNet + VietOCR.
  3. **Hiện đại 2:** YOLOv8-OBB + VietOCR (dùng OBB vì nhãn VinText là tứ giác). CRNN + CTC có thể thêm để so ở khâu nhận diện.
  Hai cấu hình hiện đại đều thuộc "phương pháp hiện đại"; đồ án vẫn là 2 phương pháp + so sánh.
- **Dữ liệu:** VinText (VinAI, CVPR 2021) — 2000 ảnh, nhãn `x1,y1,...,x4,y4,TRANSCRIPT`, chia sẵn train 1200 / val 300 / test 500. Tải từ link trong README của github.com/VinAIResearch/dict-guided (bản "Original"). Chỉ dùng cho học tập/nghiên cứu, **không phân phối lại**: dataset trên Kaggle để riêng tư, không commit ảnh lên git.
- **Toàn bộ xử lý dữ liệu, huấn luyện và đánh giá chạy trong 3 notebook trên Colab/Kaggle** (`notebooks/0{1,2,3}_*.ipynb`), không chạy trên máy cục bộ. Máy cục bộ chỉ chạy website demo (`web/`) và làm báo cáo.

## Trạng thái (cập nhật khi có thay đổi lớn)

- **Lịch sử phiên bản, phân tích kết quả và việc còn dở: xem [PHIEN_BAN.md](PHIEN_BAN.md)** — cập nhật file đó mỗi khi thêm notebook/kết quả mới.

- 2026-11-12: người dùng đã xóa toàn bộ code cục bộ cũ (`src/`, `data/splits/`, `report/tao_hinh*.py`), vì mọi thứ đã chuyển vào notebook. Ảnh hình báo cáo đã sinh trước đó vẫn còn trong `report/output/`.
- Notebook 1 → `MSER_HOG_SVM/`, Notebook 2 → `DBNet_VietOCR/`, Notebook 3 → `YOLO_VietOCR/`. Mỗi thư mục có `metrics_summary.json`, `predictions.json`, các file CSV và trọng số mô hình.
- `web/`: website demo FastAPI, đã chạy được. Đang chờ trọng số từ notebook (xem `web/README.md`). Kết quả và mô hình cũ (`outputs/eda`, `outputs/ml`, `outputs/kiem_tra_du_lieu`, `models/hog_svm.pkl`) đã xóa; `models/` đang trống; kết quả notebook nằm ở `results/`.
- Báo cáo: Chương 1–2 có nội dung; 2026-11-13 đã điền Chương 3 và Kết luận từ `results/` (kết quả notebook tải về: `MSER_HOG_SVM/v1`, `DBNet_VietOCR/v1|v2`, `YOLO_VietOCR/v1` = YOLOv8n hộp ngang, `YOLO_VietOCR/v2` = YOLOv8s-OBB + VietOCR tinh chỉnh, là "Hiện đại 2" chính thức). Hình Chương 3 ở `report/output/chuong3/`. Danh sách bảng/hình trong báo cáo là trường TOC theo style Bang/Hinh Caption.

## Báo cáo

- **File chính:** `report/Nhóm 04_Phát hiện và nhận diện chữ trong ảnh.docx`. Bản sao lưu duy nhất: `report/BaoCaoCV_Nhom04_backup.docx` — chép đè từ file chính **trước mỗi lần sửa**, không tạo thêm bản khác. `report/BaoCaoCV_Nhom04.docx` là bản cũ, không cập nhật nữa. Báo cáo chỉ làm bằng Word — không tạo/duy trì bản LaTeX.
- Định dạng theo skill `bao-cao-docx`. Khi sửa:
  - Tiêu đề dùng style **Heading 1/2/3** (số mục gõ tay: "CHƯƠNG 1.", "1.1.", "1.1.1."); chú thích hình dùng style **Hinh Caption** (đặt dưới hình), chú thích bảng dùng **Bang Caption** (đặt trên bảng). Không định dạng tay — Mục lục, Danh sách hình, Danh sách bảng là field lấy theo các style này, cập nhật bằng Ctrl+A → F9 trong Word.
  - **Chỉ ghi số liệu có trong `results/*/*/metrics_summary.json`** (hoặc log huấn luyện). Không điền số ước lượng; chưa có số thì để trống và báo người dùng.
  - Mô tả phương pháp/tham số phải khớp với code đang chạy; sửa code làm đổi tham số thì sửa luôn đoạn tương ứng trong báo cáo (hoặc báo người dùng).
- **Trích dẫn:** soạn với "[1]", "[2]"... theo thứ tự trong danh mục Tài liệu tham khảo. Sau **mỗi lần** Claude sửa file báo cáo, tự chạy `trich_dan.py` (skill global `bao-cao-docx`, `~/.claude/skills/bao-cao-docx/scripts/trich_dan.py`) để chuyển "[n]" thành trường Word tự nhảy số trước khi báo xong.
- **Kiểm chứng trích dẫn:** khi thêm tài liệu mới hoặc sửa thông tin một tài liệu, kiểm chứng bằng agent nghiên cứu (skill `nature-ref-verifier`/`nature-academic-search`, hoặc agent tra chéo nhiều nguồn) về tác giả, tiêu đề, năm, nguồn. Không kiểm chứng được thì **không tự sửa/xóa** — báo người dùng tài liệu nào và lý do.

## Kiến trúc

```
            ┌─ Notebook 1 (CPU): MSER → lọc → gom từ → tách ký tự (Otsu+VPP) → HOG+SVM ─┐
VinText ────┼─ Notebook 2 (GPU): DBNet ResNet-50 → nắn tứ giác → VietOCR ─────────────┼─> metrics_summary.json ─> so sánh / báo cáo
            └─ Notebook 3 (GPU): YOLOv8-OBB → nắn tứ giác → VietOCR ───────────────────────┘
                                         │ trọng số (.joblib/.pth/.pt) → models/
                                         v
                                   web/ (demo FastAPI, suy luận CPU)
```

- `web/pipelines/*.py` **chép lại** thuật toán và tham số suy luận của từng notebook (MSER/HOG/SVM, kiến trúc DBNet, hậu xử lý, cách cắt ảnh). Sửa tham số hay kiến trúc trong notebook thì phải sửa theo ở đây, nếu không demo sẽ cho kết quả khác số trong báo cáo.
- Tesseract/EasyOCR nếu dùng chỉ là mốc tham khảo, không thay hai nhánh.

## So sánh công bằng

- **Cùng cách chia dữ liệu:** cả 3 notebook dùng đúng split VinText gốc (train 1200 / val 300 / test 500). Tập test không dùng để chọn tham số.
- **Cùng tập test, cùng định nghĩa chỉ số:** phát hiện IoU ≥ 0.5 (bỏ qua nhãn "###"), nhận diện trên ảnh cắt theo nhãn (`recognition_gt`) tách khỏi đầu-cuối (`end_to_end`). Số liệu lấy từ `metrics_summary.json` do chính notebook ghi, không lấy số tự báo cáo của PaddleOCR/Ultralytics.
- **Thiết bị đo tốc độ khác nhau:** MSER+HOG+SVM đo trên CPU; DBNet/YOLO đo trên GPU Colab/Kaggle. Ghi rõ thiết bị, không so trực tiếp độ trễ khác thiết bị.
- **Cố định seed** và ghi vào kết quả.
- Mức công sức chỉnh tham số tương đương: grid search cho SVM ↔ vài cấu hình cho mạng, đều trên tập val.
- Tiền xử lý **không** bắt buộc giống nhau giữa hai nhánh, nhưng phải mô tả đúng trong báo cáo.

## Định dạng kết quả

Mỗi notebook ghi `results/<ten_he_thong>/metrics_summary.json` với 3 khối `detection`, `recognition_gt`, `end_to_end` (`precision`, `recall`, `f1_score`, `cer`, `wer`, `fps`, `latency_per_image_ms`...). **Giá trị tính theo phần trăm** (6.71 = 6,71%). Kèm theo: `predictions.json`, `*_results.csv`, ảnh mẫu và trọng số. Skill `/so-sanh` đọc các file này để làm bảng/biểu đồ.

**Tiêu chí so sánh trong báo cáo:** P/R/F1 phát hiện; độ chính xác từ, CER, WER nhận diện; F1 đầu-cuối; độ trễ/ảnh (ghi thiết bị); kích thước mô hình; thời gian huấn luyện; kết quả theo nhóm chiều cao chữ (<15, 15–40, >40 px); ký tự/dấu thanh hay nhầm.

## Môi trường

- `../.venv` (Python 3.12): opencv-python 5.0 (đã bỏ `cv2.HOGDescriptor` — HOG dùng `skimage.feature.hog` giống Notebook 1), numpy, scipy, scikit-image, scikit-learn, matplotlib, joblib, fastapi, uvicorn, python-multipart.
- **Chưa cài** PyTorch, torchvision, Ultralytics, VietOCR, pyclipper, shapely (cần cho 2 phương pháp hiện đại trong demo, xem `web/requirements.txt`). Phải hỏi người dùng trước khi cài vì các gói này nặng.
- Máy cục bộ có GPU Quadro P1000 4GB.

## Bố cục

```
Du_an/
├── data/raw/VinText.zip  # dữ liệu gốc — không sửa, không commit; web đọc ảnh mẫu thẳng từ zip
├── data/xuly/            # dữ liệu đã xử lý (từ xuly_data.ipynb)
├── notebooks/            # xuly_data.ipynb, 01_MSER_HOG_SVM*.ipynb, 02_DBNet_VietOCR*.ipynb, 03*.ipynb
├── models/               # trọng số chép từ results/ để web dùng (svm_character_model.joblib, best_dbnet.pth, best.pt) — không commit
├── results/              # kết quả notebook tải về: <He_thong>/vN/ (MSER_HOG_SVM/v1, DBNet_VietOCR/v1|v2, YOLO_VietOCR/v1|v2)
├── web/                  # website demo: app.py, pipelines/, static/
└── report/               # báo cáo .docx, hình đã sinh (report/output/)
```

## Quy ước code (web/)

- Thêm thư viện: cài vào `../.venv`, ghi `../requirements.txt` (gói nặng ghi ở `web/requirements.txt`), cập nhật `../requirements-lock.txt`.
- Chuỗi UTF-8, chuẩn hoá NFC trước khi so sánh.
- Không để hàm không dùng (YAGNI); không viết hai hàm cùng chức năng (DRY).
- Comment: không giải thích từng dòng. Chỉ comment lý do chọn tham số, ý nghĩa tham số không hiển nhiên, công thức hoặc giả định đặc biệt. Phần giải thích "tại sao" thì nói với người dùng trong câu trả lời.
- Sau khi sửa: chạy server rồi gọi thử `/api/predict` trên ảnh mẫu.

## Kiểm tra khi code mô hình (web/pipelines/)

Sau khi viết xong hoặc sửa đáng kể (không áp dụng cho sửa nhỏ như đổi tên biến), trước khi báo xong, chạy song song 2 agent kiểm tra (Agent tool, `subagent_type: "fork"`, effort thấp):

1. **Rà đúng/sai:** lỗi logic, sai shape/kiểu, sai dtype khi gọi OpenCV, khoá `state_dict` không khớp, xử lý EXIF/BGR-RGB.
2. **Rà khớp notebook:** tham số, tiền xử lý, hậu xử lý và cách cắt ảnh trong `web/pipelines/` phải giống notebook tương ứng; trang kết quả không trình bày số liệu gây hiểu sai (ví dụ so tốc độ đo trên CPU với GPU).

Agent phát hiện vấn đề → sửa trước khi báo xong; không chắc → báo người dùng quyết định.
