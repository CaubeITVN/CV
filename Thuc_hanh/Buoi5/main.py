"""
BÀI THỰC HÀNH BUỔI 5: TRÍCH CHỌN ĐẶC TRƯNG HOG VÀ HAAR-LIKE
MÔN HỌC: XỬ LÝ ẢNH & THỊ GIÁC MÁY TÍNH (COMPUTER VISION)
---------------------------------------------------------------------------------
Nội dung bài học:
1. Phần 1: Trích chọn đặc trưng HOG (Histogram of Oriented Gradients)
   - Chuyển ảnh sang mức xám (grayscale)
   - Tính toán ma trận gradient, biểu đồ hướng gradient theo từng block/cell
   - Trực quan hóa bản đồ đặc trưng HOG (HOG Visualization)
   - Phân tích số chiều vector đặc trưng HOG thu được

2. Phần 2: Trích chọn đặc trưng Haar (Haar-like Features)
   - Chuyển ảnh xám sang định dạng float32
   - Tính toán ma trận tích phân (Integral Image) phục vụ tính tổng vùng cực nhanh O(1)
   - Xác định vùng quan tâm ROI (top, left, height, width) và các loại kernel ('type-2-x', 'type-2-y')
   - Trích chọn danh sách tọa độ và tính toán vector đặc trưng Haar
   - Trực quan hóa các đặc trưng Haar đầu tiên trên vùng ROI của ảnh

Toàn bộ kết quả được lưu vào:
- output/ket_qua_hog.png: Ảnh so sánh gốc và HOG visualization
- output/ket_qua_haar.png: Ảnh minh họa các bộ lọc Haar-like đầu tiên
- ket_qua_tong_hop.png: Tấm hình tổng hợp toàn bộ kết quả bài thực hành
"""

import os
import sys
import io
import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.feature import hog, haar_like_feature, haar_like_feature_coord
from skimage.transform import integral_image
from skimage.draw import rectangle_perimeter

# Đảm bảo in tiếng Việt trên console Windows không bị lỗi font Unicode
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Cấu hình font chữ Matplotlib hỗ trợ tiếng Việt
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False


# ==============================================================================
# 1. HÀM TRÍCH XUẤT ĐẶC TRƯNG HOG (HISTOGRAM OF ORIENTED GRADIENTS)
# ==============================================================================
def extract_hog_features(gray_image, orientations=9, pixels_per_cell=(8, 8),
                         cells_per_block=(2, 2), block_norm='L2-Hys'):
    """
    Trích xuất đặc trưng HOG từ ảnh xám.

    Tham số:
    - gray_image: Ảnh mức xám (2D numpy array)
    - orientations: Số bins chia hướng gradient (mặc định 9 bins từ 0 - 180 độ)
    - pixels_per_cell: Kích thước mỗi ô (cell), mặc định 8x8 pixel
    - cells_per_block: Số cell trong một block chuẩn hóa, mặc định 2x2
    - block_norm: Phương pháp chuẩn hóa block (L2-Hys: chuẩn hóa L2 có cắt ngưỡng)

    Trả về:
    - features: 1D numpy array chứa toàn bộ vector đặc trưng HOG
    - hog_image: Ảnh 2D trực quan hóa các đường gradient
    """
    features, hog_image = hog(
        gray_image,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        visualize=True,
        feature_vector=True
    )
    return features, hog_image


# ==============================================================================
# 2. HÀM TRÍCH CHỌN ĐẶC TRƯNG HAAR (HAAR-LIKE FEATURES)
# ==============================================================================
def extract_haar_features(image_float, top=0, left=0, height=24, width=24,
                          feature_types=None):
    """
    Trích chọn đặc trưng Haar-like từ ma trận tích phân của ảnh.

    Tham số:
    - image_float: Ảnh mức xám định dạng float32
    - top, left: Tọa độ góc trên bên trái của vùng trích đặc trưng
    - height, width: Chiều cao và chiều rộng của cửa sổ quét
    - feature_types: Danh sách các loại đặc trưng Haar cần lấy (vd: 'type-2-x', 'type-2-y')

    Trả về:
    - features: 1D numpy array chứa giá trị các đặc trưng Haar
    - rects: Danh sách tọa độ các hình chữ nhật thành phần của từng đặc trưng
    - types: Danh sách kiểu đặc trưng tương ứng
    - ii: Ma trận tích phân (Integral Image)
    """
    if feature_types is None:
        feature_types = ['type-2-x', 'type-2-y']

    # 1. Tính ma trận tích phân (Integral Image)
    ii = integral_image(image_float)

    # 2. Sinh danh sách tọa độ các đặc trưng Haar trong cửa sổ (height x width)
    rects, types = haar_like_feature_coord(width=width, height=height, feature_type=feature_types)

    # 3. Tính toán giá trị đặc trưng Haar dựa trên integral image
    features = haar_like_feature(ii, top, left, height, width, feature_type=feature_types)

    return features, rects, types, ii


# ==============================================================================
# 3. HÀM VẼ CÁC ĐẶC TRƯNG HAAR LÊN ẢNH
# ==============================================================================
def draw_haar_features(image_float, rects, top=0, left=0, num_features=5):
    """
    Vẽ các khung viền chữ nhật của các đặc trưng Haar đầu tiên lên ảnh.
    """
    image_draw = image_float.copy()

    # Chuẩn hóa về dải [0, 1] nếu cần để hiển thị đường viền rõ nét
    if image_draw.max() > 1.0:
        image_draw = image_draw / 255.0

    for group in rects[:num_features]:
        for rect in group:
            r0, c0 = rect[0]
            r1, c1 = rect[1]
            rr, cc = rectangle_perimeter(
                (r0 + top, c0 + left),
                end=(r1 + top, c1 + left),
                shape=image_draw.shape
            )
            image_draw[rr, cc] = 1.0  # Vẽ đường viền trắng (giá trị 1.0)

    return image_draw


# ==============================================================================
# 4. CHƯƠNG TRÌNH CHÍNH
# ==============================================================================
def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(current_dir, 'output')
    os.makedirs(output_dir, exist_ok=True)

    image_path = os.path.join(current_dir, 'images.jpg')
    print("=" * 70)
    print("  BÀI THỰC HÀNH BUỔI 5: TRÍCH CHỌN ĐẶC TRƯNG HOG & HAAR-LIKE")
    print("=" * 70)

    # --------------------------------------------------------------------------
    # BƯỚC 1: ĐỌC VÀ TIỀN XỬ LÝ ẢNH
    # --------------------------------------------------------------------------
    print(f"\n[1] Đọc ảnh từ tệp: {image_path}")
    if not os.path.exists(image_path):
        print(f"LỖI: Không tìm thấy file ảnh {image_path}!")
        return

    raw_image = imread(image_path)
    if raw_image.ndim == 3:
        gray_image = rgb2gray(raw_image)
    else:
        gray_image = raw_image.astype(np.float32) / 255.0

    print(f"    - Kích thước ảnh gốc: {raw_image.shape}")
    print(f"    - Kích thước ảnh mức xám: {gray_image.shape}")

    # --------------------------------------------------------------------------
    # BƯỚC 2: TRÍCH CHỌN ĐẶC TRƯNG HOG
    # --------------------------------------------------------------------------
    print("\n[2] Thực hiện trích xuất đặc trưng HOG...")
    hog_feats, hog_img = extract_hog_features(
        gray_image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )
    print(f"    - Số bins hướng (orientations): 9")
    print(f"    - Kích thước ô (pixels_per_cell): 8x8")
    print(f"    - Khối chuẩn hóa (cells_per_block): 2x2")
    print(f"    - Số chiều vector đặc trưng HOG: {hog_feats.shape[0]}")

    # Xuất file kết quả HOG
    fig_hog, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
    ax1.imshow(gray_image, cmap=plt.cm.gray)
    ax1.set_title("Ảnh gốc (grayscale)", fontsize=13, fontweight='bold')
    ax1.axis('off')

    ax2.imshow(hog_img, cmap=plt.cm.gray)
    ax2.set_title(f"HOG Visualization (Vector dim: {hog_feats.shape[0]})", fontsize=13, fontweight='bold')
    ax2.axis('off')

    hog_output_path = os.path.join(output_dir, 'ket_qua_hog.png')
    fig_hog.tight_layout()
    fig_hog.savefig(hog_output_path, bbox_inches='tight', dpi=300)
    plt.close(fig_hog)
    print(f"    -> Đã lưu ảnh HOG chi tiết: {hog_output_path}")

    # --------------------------------------------------------------------------
    # BƯỚC 3: TRÍCH CHỌN ĐẶC TRƯNG HAAR
    # --------------------------------------------------------------------------
    print("\n[3] Thực hiện trích chọn đặc trưng Haar...")
    top, left, height, width = 0, 0, 24, 24
    feature_types = ['type-2-x', 'type-2-y']

    haar_feats, rects, types, ii = extract_haar_features(
        gray_image.astype(np.float32),
        top=top,
        left=left,
        height=height,
        width=width,
        feature_types=feature_types
    )
    print(f"    - Vùng quét ROI: [top={top}, left={left}, height={height}, width={width}]")
    print(f"    - Các loại đặc trưng sử dụng: {feature_types}")
    print(f"    - Tổng số đặc trưng Haar được trích tại vùng [{top}, {left}, {height}, {width}]: {haar_feats.shape[0]}")

    # Vẽ 5 đặc trưng Haar đầu tiên
    haar_draw = draw_haar_features(gray_image, rects, top=top, left=left, num_features=5)

    # Xuất file kết quả Haar
    fig_haar, ax_h = plt.subplots(figsize=(6, 6))
    ax_h.imshow(haar_draw, cmap="gray")
    ax_h.set_title(f"Các đặc trưng Haar đầu tiên\n(Vùng [{top}, {left}, {height}, {width}] - Tổng: {haar_feats.shape[0]})",
                   fontsize=12, fontweight='bold')
    ax_h.axis('off')

    haar_output_path = os.path.join(output_dir, 'ket_qua_haar.png')
    fig_haar.tight_layout()
    fig_haar.savefig(haar_output_path, bbox_inches='tight', dpi=300)
    plt.close(fig_haar)
    print(f"    -> Đã lưu ảnh Haar chi tiết: {haar_output_path}")

    # --------------------------------------------------------------------------
    # BƯỚC 4: TỔNG HỢP TOÀN BỘ KẾT QUẢ VÀO 1 BỨC ẢNH ket_qua_tong_hop.png
    # --------------------------------------------------------------------------
    print("\n[4] Tạo ảnh báo cáo tổng hợp (ket_qua_tong_hop.png)...")
    fig_all = plt.figure(figsize=(15, 10))

    # 1. Ảnh gốc
    ax_main1 = fig_all.add_subplot(2, 2, 1)
    ax_main1.imshow(gray_image, cmap=plt.cm.gray)
    ax_main1.set_title(f"(1) Ảnh gốc mức xám ({gray_image.shape[0]}x{gray_image.shape[1]})", fontsize=12, fontweight='bold')
    ax_main1.axis('off')

    # 2. Trực quan hóa HOG
    ax_main2 = fig_all.add_subplot(2, 2, 2)
    ax_main2.imshow(hog_img, cmap=plt.cm.gray)
    ax_main2.set_title(f"(2) Trích xuất HOG (Vector: {hog_feats.shape[0]} chiều)", fontsize=12, fontweight='bold')
    ax_main2.axis('off')

    # 3. Đặc trưng Haar trên toàn ảnh
    ax_main3 = fig_all.add_subplot(2, 2, 3)
    ax_main3.imshow(haar_draw, cmap='gray')
    ax_main3.set_title(f"(3) Đặc trưng Haar (5 bộ lọc đầu tiên tại góc [0,0,24,24])", fontsize=12, fontweight='bold')
    ax_main3.axis('off')

    # 4. Phóng to vùng ROI 24x24 của Haar để quan sát chi tiết
    ax_main4 = fig_all.add_subplot(2, 2, 4)
    roi_crop = haar_draw[top:top+height, left:left+width]
    ax_main4.imshow(roi_crop, cmap='gray', interpolation='nearest')
    ax_main4.set_title(f"(4) Chi tiết vùng Haar ROI [24x24] (Tổng: {haar_feats.shape[0]} đặc trưng)", fontsize=12, fontweight='bold')
    ax_main4.axis('on')
    ax_main4.set_xticks(range(0, width, 4))
    ax_main4.set_yticks(range(0, height, 4))

    fig_all.suptitle("KẾT QUẢ BÀI THỰC HÀNH BUỔI 5: TRÍCH CHỌN ĐẶC TRƯNG HOG & HAAR", fontsize=15, fontweight='bold', y=0.98)
    fig_all.tight_layout(rect=[0, 0.03, 1, 0.95])

    tong_hop_path = os.path.join(current_dir, 'ket_qua_tong_hop.png')
    fig_all.savefig(tong_hop_path, bbox_inches='tight', dpi=300)
    print(f"    -> Đã lưu ảnh tổng hợp: {tong_hop_path}")

    print("\n" + "=" * 70)
    print("HOÀN THÀNH TOÀN BỘ QUÁ TRÌNH TRÍCH XUẤT!")
    print(f"- Số chiều vector đặc trưng HOG: {hog_feats.shape[0]}")
    print(f"- Số chiều vector đặc trưng Haar: {haar_feats.shape[0]}")
    print("=" * 70)

    # Hiển thị cửa sổ Matplotlib khi chạy tương tác
    plt.show()


if __name__ == '__main__':
    main()

