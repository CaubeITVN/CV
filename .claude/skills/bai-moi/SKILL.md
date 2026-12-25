---
name: bai-moi
description: Tạo khung bài thực hành Computer Vision mới trong Thuc_hanh/BuoiN/ từ yêu cầu trong slide Document/Bài N (.pdf/.pptx) hoặc mô tả của người dùng. Dùng khi người dùng nói "bài mới", "làm bài X", "buổi X", "tạo bài thực hành".
argument-hint: "<số buổi hoặc mô tả yêu cầu>"
---

# Tạo bài thực hành mới

Đối số: `$ARGUMENTS` (ví dụ `6`, hoặc `lọc nhiễu Gaussian và median`).

1. **Xác định yêu cầu**
   - Nếu đối số là số `N`: đọc slide `Document/Bài N.pdf` hoặc `Document/Bài N.pptx` (tên slide không nhất thiết trùng số buổi — nếu không chắc slide nào, hỏi người dùng), liệt kê các yêu cầu/bài tập trong đó.
   - Nếu là mô tả: dùng mô tả đó; hỏi người dùng số buổi để đặt tên thư mục.
   - Tóm tắt danh sách yêu cầu (đánh số) cho người dùng trước khi viết code.

2. **Tạo thư mục** `Thuc_hanh/BuoiN/` (không có số 0 đứng đầu: `Buoi6`, không phải `Buoi06`). Nếu thư mục đã tồn tại, hỏi người dùng trước khi ghi đè.
   - `main.py`, `output/`.
   - Ảnh đầu vào `images.jpg` đặt cạnh `main.py`; nếu người dùng chưa đưa ảnh, copy `Thuc_hanh/Buoi1/images.jpg`.

3. **Viết `main.py`** theo phong cách các buổi trước (xem `Thuc_hanh/Buoi1/main.py`, `Thuc_hanh/Buoi5/main.py`):
   - Docstring đầu file liệt kê toàn bộ yêu cầu bài.
   - Khối cấu hình UTF-8 cho console Windows (mẫu trong `Thuc_hanh/CLAUDE.md`).
   - Mỗi yêu cầu là một hàm riêng; công thức tự cài bằng NumPy khi có thể, kèm so sánh với hàm OpenCV/scikit-image. Phần dài có thể tách file riêng trong `BuoiN/` rồi import.
   - `main()` in tiêu đề từng bước, lưu ảnh từng bước vào `output/`, và gom tất cả vào `ket_qua_tong_hop.png` cạnh `main.py`.
   - Kết thúc bằng `plt.show()` để người dùng xem khi tự chạy.

4. **Chạy thử**: `.venv/Scripts/python.exe Thuc_hanh/BuoiN/main.py` (MPLBACKEND=Agg nên không treo).
   Sửa đến khi chạy hết không lỗi, rồi mở `ket_qua_tong_hop.png` bằng Read để kiểm tra hình hợp lý.

5. **Báo lại** ngắn gọn: các yêu cầu đã làm, file đã tạo, lệnh để tự chạy, và điểm kiến thức chính cần nhớ của bài.
