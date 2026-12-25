# Thuc_hanh/ — Bài thực hành trên lớp

Mục tiêu là **học**, không chỉ ra kết quả:

- Ưu tiên tự cài đặt công thức bằng NumPy (ví dụ ảnh xám BT.601, HSI, CMYK, DCT, bộ lọc tần số, ảnh tích phân) rồi so sánh với hàm có sẵn của OpenCV/scikit-image, để thấy hai cách cho cùng kết quả.
- Mỗi bước có tiêu đề in ra console (`[1] Đọc ảnh...`) và comment giải thích công thức.
- Gom kết quả vào một hình tổng hợp Matplotlib `ket_qua_tong_hop.png` (cạnh `main.py`) để nộp/báo cáo, đồng thời lưu ảnh từng bước vào `output/`.

## Bố cục

Mỗi buổi học một thư mục `BuoiN/` (N = số buổi, không có số 0 đứng đầu):

```
Thuc_hanh/
├── Buoi1/   # đọc/hiển thị ảnh, kênh màu, ảnh xám, mô hình màu, độ sáng, tương phản, histogram
├── Buoi2/   # DCT/IDCT, DFT/IDFT, lọc thông thấp/thông cao lý tưởng, thông cao Gaussian
├── Buoi3/   # ảnh kết quả (ket_qua_2x2.png, ket_qua_tong_hop.png), chưa có main.py
├── Buoi5/   # trích chọn đặc trưng HOG và Haar-like
└── Buoi6/   # ghép ảnh panorama (panorama_inputs/, ket_qua_panorama.png)
```

Trong mỗi `BuoiN/`:

- `main.py` — chạy toàn bộ bài; có thể tách phần lớn ra file riêng (ví dụ `trich_xuat_hog.py`) và import vào `main.py`.
- `images.jpg` — ảnh đầu vào, đặt ngay cạnh `main.py`.
- `output/` — ảnh từng bước; `ket_qua_tong_hop.png` — hình tổng hợp.

Bài mới: dùng skill `/bai-moi` để tạo khung `BuoiN/`.

## Mẫu đầu file

Docstring đầu file liệt kê toàn bộ yêu cầu bài, sau đó là khối cấu hình UTF-8 cho console Windows (giữ nguyên, copy từ `Buoi1/main.py`):

```python
import os
import sys
import io

# Đảm bảo in tiếng Việt trên console Windows không bị lỗi encoding Unicode
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
```
