# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Môn Thị giác máy tính (Computer Vision)

Luôn trả lời bằng **tiếng Việt**. Người dùng là sinh viên — khi viết code, giải thích ngắn gọn *tại sao* (công thức, ý nghĩa tham số), không chỉ *làm gì*.

## Cấu trúc

- `Document/` — slide/bài giảng (`Bài 1.pdf`, `Bài 2.pdf`, `Bài 3.pptx`, ...). Đọc để biết yêu cầu bài tập. **Không sửa.**
- `Thuc_hanh/` — bài thực hành trên lớp (trước đây là `code/`), mỗi buổi một thư mục `BuoiN/` (hiện có Buoi1, 2, 3, 5, 6). Xem [Thuc_hanh/CLAUDE.md](Thuc_hanh/CLAUDE.md).
- `Du_an/` — đồ án môn học: **phát hiện và nhận diện chữ tiếng Việt trong ảnh cảnh thực tế** (VinText), phương pháp truyền thống (MSER + HOG + SVM) và hiện đại (DBNet/YOLOv8-OBB + VietOCR), rồi so sánh. Xem [Du_an/CLAUDE.md](Du_an/CLAUDE.md).
- `.venv/` — môi trường ảo Python 3.12 dùng chung cho cả `Thuc_hanh/` và `Du_an/`.

## Môi trường Python

- Luôn chạy bằng venv, không dùng `python` hệ thống:
  - Bash: `.venv/Scripts/python.exe <file>`
  - PowerShell: `.\.venv\Scripts\python.exe <file>`
- Cài thêm thư viện: `.venv/Scripts/python.exe -m pip install <pkg>`, rồi thêm tên gói vào `requirements.txt` và chạy lại `.venv/Scripts/python.exe -m pip freeze > requirements-lock.txt`.
- Không tự cài gói nặng (torch, tensorflow, ultralytics, paddleocr, vietocr...) khi chưa hỏi người dùng.
- Khi Claude chạy script, `MPLBACKEND=Agg` đã được đặt sẵn trong `.claude/settings.json` nên `plt.show()` / `cv2.imshow()` không treo — kiểm tra kết quả qua file ảnh được lưu ra, không dựa vào cửa sổ hiển thị.

## Git

- Repo git ở thư mục gốc này. `.gitignore` đã loại `.venv/`, dữ liệu VinText (`Du_an/data/raw/`), mô hình (`Du_an/models/`), `__pycache__/`, file tạm của Word (`~$*`).
- Commit hoặc push chỉ khi người dùng yêu cầu. Không commit ảnh/nhãn VinText (điều khoản không phân phối lại).

## Quy ước code

- Đường dẫn tính theo vị trí file: `base_dir = os.path.dirname(os.path.abspath(__file__))` — không dùng đường dẫn tuyệt đối hay phụ thuộc thư mục đang đứng.
- OpenCV đọc ảnh theo **BGR**; đổi sang RGB (`cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`) trước khi đưa vào Matplotlib.
- Kiểm tra `cv2.imread(...) is None` và báo lỗi rõ ràng kèm đường dẫn.
- Kết quả lưu vào thư mục `output/` cạnh script.
- Chạy một bài thực hành: `.venv/Scripts/python.exe Thuc_hanh/BuoiN/main.py`. Chạy demo đồ án: `.venv/Scripts/python.exe Du_an/web/app.py` (http://127.0.0.1:8000). Không có bộ test/lint.
- Comment và chuỗi in ra bằng tiếng Việt; tên biến/hàm bằng tiếng Anh hoặc tiếng Việt không dấu.
- Tên file/thư mục mới: không dấu, không khoảng trắng (`Buoi6`, `bai_tap_hog.py` — không phải `Buổi 6`).
