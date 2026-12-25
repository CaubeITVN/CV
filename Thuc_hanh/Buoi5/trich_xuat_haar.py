"""
Trích chọn đặc trưng Haar (Haar-like Features)
Theo nội dung bài học Computer Vision - Buổi 5
"""

import os
import sys
import io
import matplotlib.pyplot as plt
import numpy as np
from skimage.io import imread
from skimage.transform import integral_image
from skimage.feature import haar_like_feature, haar_like_feature_coord
from skimage.draw import rectangle_perimeter

# Đảm bảo in tiếng Việt trên console Windows
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Cấu hình font cho Matplotlib
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False

# Đường dẫn ảnh đầu vào
current_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(current_dir, 'images.jpg')

# 1. Đọc ảnh và chuyển grayscale
print(f"[1] Đang đọc ảnh từ: {image_path} và chuyển sang dạng grayscale float32")
image = imread(image_path, as_gray=True)
image = image.astype('float32')

# 2. Tính integral image
print("[2] Tính ma trận tích phân (Integral Image)...")
ii = integral_image(image)

# 3. Định nghĩa vùng trích đặc trưng Haar
top, left, height, width = 0, 0, 24, 24
feature_types = ['type-2-x', 'type-2-y']
print(f"[3] Thiết lập vùng trích đặc trưng Haar: [top={top}, left={left}, height={height}, width={width}]")
print(f"    Các loại đặc trưng Haar sử dụng: {feature_types}")

# 4. Lấy danh sách đặc trưng
print("[4] Sinh danh sách tọa độ các đặc trưng Haar...")
rects, types = haar_like_feature_coord(width=width, height=height, feature_type=feature_types)

# 5. Tính đặc trưng Haar
print("[5] Tính toán vector đặc trưng Haar...")
features = haar_like_feature(ii, top, left, height, width, feature_type=feature_types)

# 6. Hiển thị 5 đặc trưng đầu tiên
print("[6] Trực quan hóa 5 đặc trưng Haar đầu tiên trên ảnh...")
fig, ax = plt.subplots(figsize=(6, 6))

# Tạo bản sao ảnh để vẽ các hình chữ nhật đặc trưng
image_draw = image.copy()

# Vẽ 5 đặc trưng đầu
for group in rects[:5]:
    for rect in group:
        r0, c0 = rect[0]
        r1, c1 = rect[1]
        rr, cc = rectangle_perimeter((r0 + top, c0 + left),
                                     end=(r1 + top, c1 + left),
                                     shape=image.shape)
        image_draw[rr, cc] = 1.0  # vẽ đường viền trắng

ax.imshow(image_draw, cmap="gray")
ax.set_title("Các đặc trưng Haar đầu tiên", fontsize=13)
ax.axis('off')

output_dir = os.path.join(current_dir, 'output')
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'ket_qua_haar.png')
plt.tight_layout()
plt.savefig(output_path, bbox_inches='tight', dpi=300)
print(f"-> Đã lưu ảnh trực quan Haar tại: {output_path}")

print(f"Tổng số đặc trưng Haar được trích tại vùng [{top}, {left}, {height}, {width}]: {features.shape[0]}")

# Hiển thị cửa sổ đồ họa
plt.show()

