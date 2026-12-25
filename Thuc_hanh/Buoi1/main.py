"""
BÀI TẬP XỬ LÝ ẢNH & THỊ GIÁC MÁY TÍNH (COMPUTER VISION)
------------------------------------------------------
Toàn bộ nội dung yêu cầu bài tập:
1. Đọc, hiển thị, lưu bức ảnh
2. Xem các kênh màu của ảnh màu (Blue, Green, Red)
3. Chuyển ảnh màu về ảnh đa mức xám (OpenCV, BT.601, BT.709, Trung bình, Lightness)
4. Chuyển ảnh về các mô hình màu: RGB, HSC (HSV, HLS, HSI), CMY, CMYK, YCrCb, LAB
5. Tăng giảm độ sáng tối của ảnh
6. Tăng giảm độ tương phản
7. Hiển thị histogram của ảnh

Toàn bộ kết quả được hiển thị và xuất ra DUY NHẤT 1 FILE PNG tổng hợp:
ket_qua_tong_hop.png
"""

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

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Cấu hình font cho Matplotlib
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False


# ==============================================================================
# CÁC HÀM XỬ LÝ & CHUYỂN ĐỔI MÔ HÌNH MÀU
# ==============================================================================

def bgr_to_cmy(img_bgr):
    """Chuyển đổi sang mô hình màu trừ CMY: C = 255 - R, M = 255 - G, Y = 255 - B"""
    b, g, r = cv2.split(img_bgr)
    c = 255 - r
    m = 255 - g
    y = 255 - b
    img_cmy = cv2.merge([c, m, y])
    return img_cmy, c, m, y


def bgr_to_cmyk(img_bgr):
    """Chuyển đổi sang mô hình in ấn 4 màu CMYK (Cyan, Magenta, Yellow, Black)"""
    bgr_norm = img_bgr.astype(np.float32) / 255.0
    b = bgr_norm[:, :, 0]
    g = bgr_norm[:, :, 1]
    r = bgr_norm[:, :, 2]

    c_temp = 1.0 - r
    m_temp = 1.0 - g
    y_temp = 1.0 - b

    k = np.minimum(np.minimum(c_temp, m_temp), y_temp)
    one_minus_k = 1.0 - k
    eps = 1e-7
    valid_mask = one_minus_k > eps

    c = np.zeros_like(k)
    m = np.zeros_like(k)
    y = np.zeros_like(k)

    c[valid_mask] = (c_temp[valid_mask] - k[valid_mask]) / one_minus_k[valid_mask]
    m[valid_mask] = (m_temp[valid_mask] - k[valid_mask]) / one_minus_k[valid_mask]
    y[valid_mask] = (y_temp[valid_mask] - k[valid_mask]) / one_minus_k[valid_mask]

    c_u8 = (c * 255.0).clip(0, 255).astype(np.uint8)
    m_u8 = (m * 255.0).clip(0, 255).astype(np.uint8)
    y_u8 = (y * 255.0).clip(0, 255).astype(np.uint8)
    k_u8 = (k * 255.0).clip(0, 255).astype(np.uint8)

    return c_u8, m_u8, y_u8, k_u8


def bgr_to_hsi(img_bgr):
    """Chuyển đổi sang HSI (Hue, Saturation, Intensity) theo chuẩn Digital Image Processing (Gonzalez)"""
    bgr_norm = img_bgr.astype(np.float32) / 255.0
    b = bgr_norm[:, :, 0]
    g = bgr_norm[:, :, 1]
    r = bgr_norm[:, :, 2]
    eps = 1e-6

    # 1. Intensity (I)
    I = (r + g + b) / 3.0

    # 2. Saturation (S)
    min_rgb = np.minimum(np.minimum(r, g), b)
    S = 1.0 - (3.0 * min_rgb) / (r + g + b + eps)
    S[r + g + b < eps] = 0.0

    # 3. Hue (H)
    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g)**2 + (r - b) * (g - b)) + eps
    theta = np.arccos(np.clip(num / den, -1.0, 1.0))

    H = theta.copy()
    H[b > g] = 2.0 * np.pi - H[b > g]
    H_deg = np.rad2deg(H)
    H_deg[S < eps] = 0.0

    H_u8 = ((H_deg / 360.0) * 255.0).clip(0, 255).astype(np.uint8)
    S_u8 = (S * 255.0).clip(0, 255).astype(np.uint8)
    I_u8 = (I * 255.0).clip(0, 255).astype(np.uint8)

    img_hsi = cv2.merge([H_u8, S_u8, I_u8])
    return img_hsi, H_u8, S_u8, I_u8


# ==============================================================================
# HÀM CHÍNH (MAIN)
# ==============================================================================

def main():
    print("=" * 65)
    print("CHƯƠNG TRÌNH XỬ LÝ ẢNH TỔNG HỢP (HIỂN THỊ TRONG 1 FILE PNG)")
    print("=" * 65)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_path = os.path.join(base_dir, "images", "images.jpg")
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(output_dir, exist_ok=True)

    # 1. ĐỌC ẢNH
    print("[1] Đọc bức ảnh...")
    img_bgr = cv2.imread(input_path)
    if img_bgr is None:
        print(f"[-] Lỗi: Không thể tìm thấy ảnh tại: {input_path}")
        return

    height, width, ch = img_bgr.shape
    print(f"    - Kích thước: {width} x {height} px | Kênh màu: {ch} | Kiểu: {img_bgr.dtype}")

    # Lưu ảnh gốc đã đọc
    cv2.imwrite(os.path.join(output_dir, "1_anh_goc.jpg"), img_bgr)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 2. XEM CÁC KÊNH MÀU
    print("[2] Tách các kênh màu (Red, Green, Blue)...")
    b, g, r = cv2.split(img_bgr)
    zeros = np.zeros_like(b)
    img_only_b = cv2.merge([b, zeros, zeros])  # BGR
    img_only_g = cv2.merge([zeros, g, zeros])
    img_only_r = cv2.merge([zeros, zeros, r])

    # 3. CHUYỂN ẢNH ĐA MỨC XÁM
    print("[3] Chuyển đổi ảnh đa mức xám...")
    gray_opencv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    r_f, g_f, b_f = r.astype(np.float32), g.astype(np.float32), b.astype(np.float32)
    gray_bt601 = (0.299 * r_f + 0.587 * g_f + 0.114 * b_f).astype(np.uint8)
    gray_bt709 = (0.2126 * r_f + 0.7152 * g_f + 0.0722 * b_f).astype(np.uint8)
    gray_avg = ((r_f + g_f + b_f) / 3.0).astype(np.uint8)

    # 4. CHUYỂN ĐỔI MÔ HÌNH MÀU
    print("[4] Chuyển đổi mô hình màu (RGB, HSC/HSV/HSI, CMY, CMYK, YCrCb, LAB)...")
    img_hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h_hsv, s_hsv, v_hsv = cv2.split(img_hsv)
    img_hsi, h_hsi, s_hsi, i_hsi = bgr_to_hsi(img_bgr)
    img_cmy, c_cmy, m_cmy, y_cmy = bgr_to_cmy(img_bgr)
    c_cmyk, m_cmyk, y_cmyk, k_cmyk = bgr_to_cmyk(img_bgr)
    img_ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2Lab)

    # 5. TĂNG GIẢM ĐỘ SÁNG TỐI CỦA ẢNH
    print("[5] Xử lý tăng giảm độ sáng tối của ảnh...")
    # Công thức: g(x) = f(x) + beta
    bright_img = cv2.convertScaleAbs(img_bgr, alpha=1.0, beta=60)   # Tăng độ sáng (+60)
    dark_img = cv2.convertScaleAbs(img_bgr, alpha=1.0, beta=-60)    # Giảm độ sáng / Làm tối (-60)

    # 6. TĂNG GIẢM ĐỘ TƯƠNG PHẢN
    print("[6] Xử lý tăng giảm độ tương phản...")
    # Công thức: g(x) = alpha * f(x)
    high_contrast = cv2.convertScaleAbs(img_bgr, alpha=1.6, beta=0)  # Tăng tương phản (alpha = 1.6)
    low_contrast = cv2.convertScaleAbs(img_bgr, alpha=0.5, beta=0)   # Giảm tương phản (alpha = 0.5)

    # 7. TÍNH TOÁN HISTOGRAM
    print("[7] Tính toán biểu đồ Histogram...")
    # Histogram ảnh xám
    hist_gray = cv2.calcHist([gray_opencv], [0], None, [256], [0, 256])
    hist_bright = cv2.calcHist([cv2.cvtColor(bright_img, cv2.COLOR_BGR2GRAY)], [0], None, [256], [0, 256])
    hist_dark = cv2.calcHist([cv2.cvtColor(dark_img, cv2.COLOR_BGR2GRAY)], [0], None, [256], [0, 256])
    hist_high_con = cv2.calcHist([cv2.cvtColor(high_contrast, cv2.COLOR_BGR2GRAY)], [0], None, [256], [0, 256])
    hist_low_con = cv2.calcHist([cv2.cvtColor(low_contrast, cv2.COLOR_BGR2GRAY)], [0], None, [256], [0, 256])

    # ==============================================================================
    # HIỂN THỊ TẤT CẢ VÀO DUY NHẤT 1 FILE PNG (6 HÀNG x 4 CỘT = 24 Ô TRỰC QUAN)
    # ==============================================================================
    print("\n[+] Đang tổng hợp toàn bộ kết quả vào 1 biểu đồ duy nhất...")

    fig, axes = plt.subplots(6, 4, figsize=(20, 26))
    fig.patch.set_facecolor('#F8F9FA')
    fig.suptitle("BÁO CÁO TỔNG HỢP BÀI TẬP XỬ LÝ ẢNH & THỊ GIÁC MÁY TÍNH", fontsize=20, fontweight='bold', y=0.995)

    # ------------------ HÀNG 1: 1. ĐỌC ẢNH & 2. XEM CÁC KÊNH MÀU ------------------
    axes[0, 0].imshow(img_rgb)
    axes[0, 0].set_title("1. Ảnh gốc (RGB)", fontsize=11, fontweight='bold', pad=6)
    axes[0, 0].axis("off")

    axes[0, 1].imshow(cv2.cvtColor(img_only_r, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title("2. Kênh Red (Màu đỏ)", fontsize=11, fontweight='bold', pad=6)
    axes[0, 1].axis("off")

    axes[0, 2].imshow(cv2.cvtColor(img_only_g, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title("2. Kênh Green (Màu lục)", fontsize=11, fontweight='bold', pad=6)
    axes[0, 2].axis("off")

    axes[0, 3].imshow(cv2.cvtColor(img_only_b, cv2.COLOR_BGR2RGB))
    axes[0, 3].set_title("2. Kênh Blue (Màu lam)", fontsize=11, fontweight='bold', pad=6)
    axes[0, 3].axis("off")

    # ------------------ HÀNG 2: 3. CHUYỂN ẢNH ĐA MỨC XÁM ------------------
    axes[1, 0].imshow(gray_opencv, cmap='gray')
    axes[1, 0].set_title("3. Mức xám (OpenCV)", fontsize=11, fontweight='bold', pad=6)
    axes[1, 0].axis("off")

    axes[1, 1].imshow(gray_bt601, cmap='gray')
    axes[1, 1].set_title("3. Mức xám (BT.601: 0.299R+0.587G+0.114B)", fontsize=11, fontweight='bold', pad=6)
    axes[1, 1].axis("off")

    axes[1, 2].imshow(gray_bt709, cmap='gray')
    axes[1, 2].set_title("3. Mức xám (BT.709 HDTV)", fontsize=11, fontweight='bold', pad=6)
    axes[1, 2].axis("off")

    axes[1, 3].imshow(gray_avg, cmap='gray')
    axes[1, 3].set_title("3. Mức xám (Trung bình cộng: (R+G+B)/3)", fontsize=11, fontweight='bold', pad=6)
    axes[1, 3].axis("off")

    # ------------------ HÀNG 3: 4. CÁC MÔ HÌNH MÀU (HSV, HSI, CMY, YCrCb) ------------------
    axes[2, 0].imshow(img_hsv)
    axes[2, 0].set_title("4. Mô hình HSV (Đại diện HSC)", fontsize=11, fontweight='bold', pad=6)
    axes[2, 0].axis("off")

    axes[2, 1].imshow(img_hsi)
    axes[2, 1].set_title("4. Mô hình HSI (Gonzalez)", fontsize=11, fontweight='bold', pad=6)
    axes[2, 1].axis("off")

    axes[2, 2].imshow(img_cmy)
    axes[2, 2].set_title("4. Mô hình CMY (Màu trừ)", fontsize=11, fontweight='bold', pad=6)
    axes[2, 2].axis("off")

    axes[2, 3].imshow(img_ycrcb)
    axes[2, 3].set_title("4. Mô hình YCrCb (Chuẩn truyền hình)", fontsize=11, fontweight='bold', pad=6)
    axes[2, 3].axis("off")

    # ------------------ HÀNG 4: 4. CHI TIẾT CÁC KÊNH CMYK ------------------
    axes[3, 0].imshow(c_cmyk, cmap='Blues')
    axes[3, 0].set_title("4. CMYK - Kênh Cyan (C)", fontsize=11, fontweight='bold', pad=6)
    axes[3, 0].axis("off")

    axes[3, 1].imshow(m_cmyk, cmap='RdPu')
    axes[3, 1].set_title("4. CMYK - Kênh Magenta (M)", fontsize=11, fontweight='bold', pad=6)
    axes[3, 1].axis("off")

    axes[3, 2].imshow(y_cmyk, cmap='YlOrBr')
    axes[3, 2].set_title("4. CMYK - Kênh Yellow (Y)", fontsize=11, fontweight='bold', pad=6)
    axes[3, 2].axis("off")

    axes[3, 3].imshow(k_cmyk, cmap='gray')
    axes[3, 3].set_title("4. CMYK - Kênh Black (K)", fontsize=11, fontweight='bold', pad=6)
    axes[3, 3].axis("off")

    # ------------------ HÀNG 5: 5. ĐỘ SÁNG & 6. ĐỘ TƯƠNG PHẢN ------------------
    axes[4, 0].imshow(cv2.cvtColor(bright_img, cv2.COLOR_BGR2RGB))
    axes[4, 0].set_title("5. Tăng độ sáng (Brightness +60)", fontsize=11, fontweight='bold', pad=6)
    axes[4, 0].axis("off")

    axes[4, 1].imshow(cv2.cvtColor(dark_img, cv2.COLOR_BGR2RGB))
    axes[4, 1].set_title("5. Giảm độ sáng / Làm tối (-60)", fontsize=11, fontweight='bold', pad=6)
    axes[4, 1].axis("off")

    axes[4, 2].imshow(cv2.cvtColor(high_contrast, cv2.COLOR_BGR2RGB))
    axes[4, 2].set_title("6. Tăng tương phản (Contrast x1.6)", fontsize=11, fontweight='bold', pad=6)
    axes[4, 2].axis("off")

    axes[4, 3].imshow(cv2.cvtColor(low_contrast, cv2.COLOR_BGR2RGB))
    axes[4, 3].set_title("6. Giảm tương phản (Contrast x0.5)", fontsize=11, fontweight='bold', pad=6)
    axes[4, 3].axis("off")

    # ------------------ HÀNG 6: 7. HIỂN THỊ HISTOGRAM ------------------
    # 7.1 Histogram 3 kênh BGR của ảnh gốc
    colors = ('b', 'g', 'r')
    for i, col in enumerate(colors):
        h = cv2.calcHist([img_bgr], [i], None, [256], [0, 256])
        axes[5, 0].plot(h, color=col, linewidth=1.5, label=f"Kênh {'Blue' if col=='b' else 'Green' if col=='g' else 'Red'}")
    axes[5, 0].set_title("7. Histogram 3 kênh màu BGR", fontsize=11, fontweight='bold', pad=6)
    axes[5, 0].set_xlim([0, 256])
    axes[5, 0].grid(True, linestyle="--", alpha=0.5)
    axes[5, 0].legend(fontsize=9)

    # 7.2 Histogram ảnh xám gốc
    axes[5, 1].plot(hist_gray, color='black', linewidth=1.5)
    axes[5, 1].fill_between(range(256), hist_gray.flatten(), color='gray', alpha=0.3)
    axes[5, 1].set_title("7. Histogram ảnh đa mức xám", fontsize=11, fontweight='bold', pad=6)
    axes[5, 1].set_xlim([0, 256])
    axes[5, 1].grid(True, linestyle="--", alpha=0.5)

    # 7.3 So sánh Histogram độ sáng
    axes[5, 2].plot(hist_gray, color='black', label="Ảnh gốc", linewidth=1.2)
    axes[5, 2].plot(hist_bright, color='orange', label="Tăng sáng (+60)", linewidth=1.2)
    axes[5, 2].plot(hist_dark, color='navy', label="Giảm sáng (-60)", linewidth=1.2)
    axes[5, 2].set_title("7. Histogram so sánh độ sáng", fontsize=11, fontweight='bold', pad=6)
    axes[5, 2].set_xlim([0, 256])
    axes[5, 2].grid(True, linestyle="--", alpha=0.5)
    axes[5, 2].legend(fontsize=8)

    # 7.4 So sánh Histogram độ tương phản
    axes[5, 3].plot(hist_gray, color='black', label="Ảnh gốc", linewidth=1.2)
    axes[5, 3].plot(hist_high_con, color='red', label="Tăng tương phản (x1.6)", linewidth=1.2)
    axes[5, 3].plot(hist_low_con, color='purple', label="Giảm tương phản (x0.5)", linewidth=1.2)
    axes[5, 3].set_title("7. Histogram so sánh độ tương phản", fontsize=11, fontweight='bold', pad=6)
    axes[5, 3].set_xlim([0, 256])
    axes[5, 3].grid(True, linestyle="--", alpha=0.5)
    axes[5, 3].legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.985])

    # LƯU DUY NHẤT 1 FILE PNG TỔNG HỢP THEO YÊU CẦU
    master_png_path = os.path.join(output_dir, "ket_qua_tong_hop.png")
    master_png_root = os.path.join(base_dir, "ket_qua_tong_hop.png")

    plt.savefig(master_png_path, dpi=200, bbox_inches='tight')
    plt.savefig(master_png_root, dpi=200, bbox_inches='tight')

    print(f"\n[+] THÀNH CÔNG! Đã lưu toàn bộ kết quả vào 1 file duy nhất:")
    print(f"    -> {master_png_path}")
    print(f"    -> {master_png_root}")
    print("[+] Đang mở cửa sổ hình ảnh tổng hợp...")
    plt.show()


if __name__ == "__main__":
    main()
