"""
Trích xuất đặc trưng HOG (Histogram of Oriented Gradients)
Theo nội dung bài học Computer Vision - Buổi 5
"""

import os
import sys
import io
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.feature import hog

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

# 1. Đọc ảnh và chuyển sang ảnh xám
print(f"[1] Đang đọc ảnh từ: {image_path}")
image = imread(image_path)
if image.ndim == 3:
    gray_image = rgb2gray(image)
else:
    gray_image = image

# 2. Trích xuất đặc trưng HOG
print("[2] Đang trích xuất đặc trưng HOG...")
features, hog_image = hog(
    gray_image,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm='L2-Hys',
    visualize=True,
    feature_vector=True
)

# 3. Hiển thị ảnh gốc và HOG
print("[3] Hiển thị và lưu kết quả HOG...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)

ax1.imshow(gray_image, cmap=plt.cm.gray)
ax1.set_title('Ảnh gốc (grayscale)', fontsize=13)
ax1.axis('off')

ax2.imshow(hog_image, cmap=plt.cm.gray)
ax2.set_title('HOG Visualization', fontsize=13)
ax2.axis('off')

output_dir = os.path.join(current_dir, 'output')
os.makedirs(output_dir, exist_ok=True)
output_path = os.path.join(output_dir, 'ket_qua_hog.png')
plt.tight_layout()
plt.savefig(output_path, bbox_inches='tight', dpi=300)
print(f"-> Đã lưu ảnh trực quan HOG tại: {output_path}")

print(f"Số chiều vector đặc trưng HOG: {features.shape[0]}")

# Hiển thị cửa sổ đồ họa
plt.show()

