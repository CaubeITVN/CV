"""
BÀI THỰC HÀNH BUỔI 2: CHUYỂN ĐỔI GIỮA MIỀN KHÔNG GIAN SANG MIỀN TẦN SỐ
VÀ CÁC BỘ LỌC TRONG MIỀN TẦN SỐ (CV - COMPUTER VISION)
---------------------------------------------------------------------------------
Nội dung chương trình theo giáo trình (Slide 27 - 31):
1. Phần 1 (Slide 27): Biến đổi Cosin rời rạc 2D (DCT & IDCT)
2. Phần 2 (Slide 28): Biến đổi Fourier rời rạc 2D (DFT & IDFT), Phổ biên độ & Phổ pha
3. Phần 3 (Slide 29): Bộ lọc thông thấp lý tưởng (Ideal Low-pass Filter - ILPF)
4. Phần 4 (Slide 30): Bộ lọc thông cao lý tưởng (Ideal High-pass Filter - IHPF)
5. Phần 5 (Slide 31): Bộ lọc thông cao Gaussian (Gaussian High-pass Filter - GHPF)

Kết quả được lưu vào file tổng hợp: image.png
và các hình thành phần chi tiết trong thư mục output/
"""

import os
import sys
import io

# Đảm bảo in tiếng Việt trên console Windows không bị lỗi Unicode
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
from scipy.fftpack import dct, idct

# Cấu hình font cho Matplotlib hỗ trợ tiếng Việt
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Segoe UI']
plt.rcParams['axes.unicode_minus'] = False


# ==============================================================================
# 1. CÁC HÀM BIẾN ĐỔI DCT VÀ IDCT 2D (THEO SLIDE TRANG 27)
# ==============================================================================

def dct2(a):
    """
    Biến đổi Cosin rời rạc 2 chiều (2D DCT):
    Áp dụng DCT 1D lần lượt lên từng hàng và từng cột (thông qua ma trận chuyển vị .T)
    Chuẩn hóa norm='ortho' giúp biến đổi trực giao và bảo toàn năng lượng.
    """
    return dct(dct(a.T, norm='ortho').T, norm='ortho')


def idct2(a):
    """
    Biến đổi Cosin rời rạc ngược 2 chiều (2D IDCT):
    Tái tạo lại tín hiệu ảnh trong miền không gian từ các hệ số tần số DCT.
    """
    return idct(idct(a.T, norm='ortho').T, norm='ortho')


# ==============================================================================
# CHƯƠNG TRÌNH CHÍNH
# ==============================================================================

def main():
    print("=" * 75)
    print(" BÀI THỰC HÀNH BUỔI 2: BIẾN ĐỔI MIỀN TẦN SỐ & BỘ LỌC TẦN SỐ (DCT / FFT)")
    print("=" * 75)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_image_path = os.path.join(base_dir, "images.jpg")
    output_dir = os.path.join(base_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    unified_output_path = os.path.join(base_dir, "image.png")

    # --------------------------------------------------------------------------
    # BƯỚC 0: ĐỌC ẢNH ĐẦU VÀO
    # --------------------------------------------------------------------------
    print(f"\n[0] Đang đọc ảnh từ: {input_image_path}")
    if not os.path.exists(input_image_path):
        raise FileNotFoundError(f"Không tìm thấy ảnh tại: {input_image_path}")

    # Đọc ảnh xám như hướng dẫn trong các slide
    img_gray = cv2.imread(input_image_path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        raise ValueError(f"Không thể đọc file ảnh: {input_image_path}")

    rows, cols = img_gray.shape
    crow, ccol = rows // 2, cols // 2
    print(f" -> Kích thước ảnh: {rows} x {cols} pixels (Tâm tần số: row={crow}, col={ccol})")

    # ==========================================================================
    # PHẦN 1: BIẾN ĐỔI DCT VÀ IDCT (SLIDE 27)
    # ==========================================================================
    print("\n" + "-" * 75)
    print("[1] Thực hiện biến đổi DCT và IDCT (Slide 27)")
    print("    - Công thức: dct2(a) = dct(dct(a.T, norm='ortho').T, norm='ortho')")
    print("    - Ý nghĩa: Nén năng lượng vào góc trên bên trái (tần số thấp - DC và AC thấp).")

    img_f32 = np.float32(img_gray)
    dct_img = dct2(img_f32)
    reconstructed_dct = idct2(dct_img)

    # Đánh giá sai số tái tạo
    dct_mse = np.mean((img_f32 - reconstructed_dct) ** 2)
    dct_max_diff = np.max(np.abs(img_f32 - reconstructed_dct))
    print(f"    - Sai số trung bình bình phương (MSE): {dct_mse:.6e}")
    print(f"    - Chênh lệch cực đại giữa ảnh gốc và ảnh tái tạo: {dct_max_diff:.6e} (gần như bằng 0)")

    # Lưu hình riêng cho Slide 27 (theo đúng bố cục 1x3 trong slide)
    fig_s27, axes_s27 = plt.subplots(1, 3, figsize=(15, 5))
    axes_s27[0].imshow(img_f32, cmap='gray')
    axes_s27[0].set_title('Ảnh gốc', fontsize=12, fontweight='bold')
    axes_s27[0].axis('off')

    axes_s27[1].imshow(np.log(np.abs(dct_img) + 1), cmap='gray')
    axes_s27[1].set_title('Biến đổi Cosin rời rạc (DCT)', fontsize=12, fontweight='bold')
    axes_s27[1].axis('off')

    axes_s27[2].imshow(reconstructed_dct, cmap='gray')
    axes_s27[2].set_title('Ảnh tái tạo từ IDCT', fontsize=12, fontweight='bold')
    axes_s27[2].axis('off')

    plt.tight_layout()
    fig_s27.savefig(os.path.join(output_dir, "slide27_dct_idct.png"), bbox_inches='tight', dpi=150)
    plt.close(fig_s27)
    print("    -> Đã lưu ảnh Slide 27: output/slide27_dct_idct.png")

    # ==========================================================================
    # PHẦN 2: BIẾN ĐỔI FOURIER (DFT & IDFT) (SLIDE 28)
    # ==========================================================================
    print("\n" + "-" * 75)
    print("[2] Thực hiện biến đổi Fourier 2D (DFT & IDFT) (Slide 28)")
    print("    - Hàm np.fft.fft2(img): Chuyển ảnh sang miền tần số phức F(u,v)")
    print("    - Hàm np.fft.fftshift(f): Dịch thành phần DC (tần số 0) về trung tâm phổ")
    print("    - Phổ biên độ: Magnitude = 20 * log(|F| + 1)")
    print("    - Phổ pha: Phase = angle(F) ∈ [-π, π]")
    print("    - np.fft.ifftshift & np.fft.ifft2: Tái tạo lại ảnh ban đầu")

    f = np.fft.fft2(img_gray)
    fshift = np.fft.fftshift(f)

    # Phổ biên độ và pha
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)
    phase_spectrum = np.angle(fshift)

    # Biến đổi ngược Fourier
    f_ishift = np.fft.ifftshift(fshift)
    img_reconstructed_fft = np.fft.ifft2(f_ishift)
    img_reconstructed_fft = np.abs(img_reconstructed_fft)

    fft_mse = np.mean((img_gray.astype(np.float64) - img_reconstructed_fft) ** 2)
    print(f"    - Sai số tái tạo DFT/IDFT (MSE): {fft_mse:.6e}")

    # Lưu hình riêng cho Slide 28 (theo đúng bố cục 1x4 trong slide)
    fig_s28, axes_s28 = plt.subplots(1, 4, figsize=(20, 5))
    axes_s28[0].imshow(img_gray, cmap='gray')
    axes_s28[0].set_title('Ảnh gốc', fontsize=12, fontweight='bold')
    axes_s28[0].axis('off')

    axes_s28[1].imshow(magnitude_spectrum, cmap='gray')
    axes_s28[1].set_title('Phổ biên độ', fontsize=12, fontweight='bold')
    axes_s28[1].axis('off')

    axes_s28[2].imshow(phase_spectrum, cmap='gray')
    axes_s28[2].set_title('Phổ pha', fontsize=12, fontweight='bold')
    axes_s28[2].axis('off')

    axes_s28[3].imshow(img_reconstructed_fft, cmap='gray')
    axes_s28[3].set_title('Ảnh tái tạo từ IDFT', fontsize=12, fontweight='bold')
    axes_s28[3].axis('off')

    plt.tight_layout()
    fig_s28.savefig(os.path.join(output_dir, "slide28_fourier_dft_idft.png"), bbox_inches='tight', dpi=150)
    plt.close(fig_s28)
    print("    -> Đã lưu ảnh Slide 28: output/slide28_fourier_dft_idft.png")

    # ==========================================================================
    # PHẦN 3: BỘ LỌC THÔNG THẤP LÝ TƯỞNG (IDEAL LOW-PASS FILTER) (SLIDE 29)
    # ==========================================================================
    print("\n" + "-" * 75)
    print("[3] Biến đổi lọc thông thấp lý tưởng (ILPF) (Slide 29)")
    print("    - Bán kính cắt: radius = 50")
    print("    - Mặt nạ: Mask = 1 bên trong đường tròn bán kính R, = 0 bên ngoài")
    print("    - Kết quả: Giữ lại tần số thấp (làm mờ ảnh), sinh hiện tượng ringing do hàm cắt đột ngột.")

    radius_ilpf = 50
    mask_ilpf = np.zeros((rows, cols), np.uint8)
    cv2.circle(mask_ilpf, (ccol, crow), radius_ilpf, 1, thickness=-1)

    # Áp dụng mặt nạ lên phổ đã dịch tâm
    fshift_ilpf = fshift * mask_ilpf

    # Biến đổi ngược
    f_ishift_ilpf = np.fft.ifftshift(fshift_ilpf)
    img_filtered_ilpf = np.fft.ifft2(f_ishift_ilpf)
    img_filtered_ilpf = np.abs(img_filtered_ilpf)

    # Lưu hình riêng cho Slide 29 (1x3 như slide)
    fig_s29, axes_s29 = plt.subplots(1, 3, figsize=(15, 5))
    axes_s29[0].imshow(img_gray, cmap='gray')
    axes_s29[0].set_title('Ảnh gốc', fontsize=12, fontweight='bold')
    axes_s29[0].axis('off')

    axes_s29[1].imshow(np.log(np.abs(fshift) + 1), cmap='gray')
    axes_s29[1].set_title('Phổ biên độ gốc', fontsize=12, fontweight='bold')
    axes_s29[1].axis('off')

    axes_s29[2].imshow(img_filtered_ilpf, cmap='gray')
    axes_s29[2].set_title('Ảnh sau lọc thông thấp', fontsize=12, fontweight='bold')
    axes_s29[2].axis('off')

    plt.tight_layout()
    fig_s29.savefig(os.path.join(output_dir, "slide29_loc_thong_thap_ideal.png"), bbox_inches='tight', dpi=150)
    plt.close(fig_s29)
    print("    -> Đã lưu ảnh Slide 29: output/slide29_loc_thong_thap_ideal.png")

    # ==========================================================================
    # PHẦN 4: BỘ LỌC THÔNG CAO LÝ TƯỞNG (IDEAL HIGH-PASS FILTER) (SLIDE 30)
    # ==========================================================================
    print("\n" + "-" * 75)
    print("[4] Bộ lọc thông cao lý tưởng (IHPF) (Slide 30)")
    print("    - Bán kính cắt: radius = 50")
    print("    - Mặt nạ: Mask = 0 bên trong hình tròn bán kính R, = 1 bên ngoài")
    print("    - Kết quả: Triệt tiêu tần số thấp, giữ lại tần số cao (làm nổi bật đường viền, cạnh sắc nét).")

    radius_ihpf = 50
    mask_ihpf = np.ones((rows, cols), np.uint8)
    cv2.circle(mask_ihpf, (ccol, crow), radius_ihpf, 0, thickness=-1)

    # Áp dụng mặt nạ
    fshift_ihpf = fshift * mask_ihpf

    # Biến đổi ngược
    f_ishift_ihpf = np.fft.ifftshift(fshift_ihpf)
    img_filtered_ihpf = np.fft.ifft2(f_ishift_ihpf)
    img_filtered_ihpf = np.abs(img_filtered_ihpf)

    # Lưu hình riêng cho Slide 30 (1x3 như slide)
    fig_s30, axes_s30 = plt.subplots(1, 3, figsize=(15, 5))
    axes_s30[0].imshow(img_gray, cmap='gray')
    axes_s30[0].set_title('Ảnh gốc', fontsize=12, fontweight='bold')
    axes_s30[0].axis('off')

    axes_s30[1].imshow(np.log(np.abs(fshift) + 1), cmap='gray')
    axes_s30[1].set_title('Phổ biên độ gốc', fontsize=12, fontweight='bold')
    axes_s30[1].axis('off')

    axes_s30[2].imshow(img_filtered_ihpf, cmap='gray')
    axes_s30[2].set_title('Ảnh sau lọc thông cao', fontsize=12, fontweight='bold')
    axes_s30[2].axis('off')

    plt.tight_layout()
    fig_s30.savefig(os.path.join(output_dir, "slide30_loc_thong_cao_ideal.png"), bbox_inches='tight', dpi=150)
    plt.close(fig_s30)
    print("    -> Đã lưu ảnh Slide 30: output/slide30_loc_thong_cao_ideal.png")

    # ==========================================================================
    # PHẦN 5: BỘ LỌC THÔNG CAO GAUSSIAN (GAUSSIAN HIGH-PASS FILTER) (SLIDE 31)
    # ==========================================================================
    print("\n" + "-" * 75)
    print("[5] Lọc thông cao Gaussian (GHPF) (Slide 31)")
    print("    - Tần số cắt: D0 = 50")
    print("    - Hàm truyền: H(u,v) = 1 - exp(-(U^2 + V^2) / (2 * D0^2))")
    print("    - Ưu điểm vượt trội: Hàm truyền trơn tru, hoàn toàn KHÔNG có hiện tượng gợn sóng (ringing)!")

    D0 = 50
    u = np.arange(rows)
    v = np.arange(cols)
    U, V = np.meshgrid(u - crow, v - ccol, indexing='ij')

    # Hàm lọc Gaussian High-pass
    H_ghpf = 1.0 - np.exp(-(U**2 + V**2) / (2.0 * (D0**2)))

    # Áp dụng bộ lọc
    fshift_ghpf = fshift * H_ghpf

    # Biến đổi ngược
    f_ishift_ghpf = np.fft.ifftshift(fshift_ghpf)
    img_filtered_ghpf = np.fft.ifft2(f_ishift_ghpf)
    img_filtered_ghpf = np.abs(img_filtered_ghpf)

    # Lưu hình riêng cho Slide 31 (1x3 như slide)
    fig_s31, axes_s31 = plt.subplots(1, 3, figsize=(15, 5))
    axes_s31[0].imshow(img_gray, cmap='gray')
    axes_s31[0].set_title('Ảnh gốc', fontsize=12, fontweight='bold')
    axes_s31[0].axis('off')

    axes_s31[1].imshow(np.log(np.abs(fshift) + 1), cmap='gray')
    axes_s31[1].set_title('Phổ biên độ gốc', fontsize=12, fontweight='bold')
    axes_s31[1].axis('off')

    axes_s31[2].imshow(img_filtered_ghpf, cmap='gray')
    axes_s31[2].set_title('Ảnh sau lọc thông cao Gaussian', fontsize=12, fontweight='bold')
    axes_s31[2].axis('off')

    plt.tight_layout()
    fig_s31.savefig(os.path.join(output_dir, "slide31_loc_thong_cao_gaussian.png"), bbox_inches='tight', dpi=150)
    plt.close(fig_s31)
    print("    -> Đã lưu ảnh Slide 31: output/slide31_loc_thong_cao_gaussian.png")

    # ==========================================================================
    # TỔNG HỢP TOÀN BỘ KẾT QUẢ VÀO 1 FILE: image.png
    # ==========================================================================
    print("\n" + "=" * 75)
    print(f" Đang vẽ và xuất toàn bộ kết quả vào 1 file duy nhất: {unified_output_path}")
    print("=" * 75)

    fig, axes = plt.subplots(5, 4, figsize=(20, 24))
    plt.subplots_adjust(top=0.96, bottom=0.03, hspace=0.35, wspace=0.2)

    fig.suptitle(
        "BÀI THỰC HÀNH BUỔI 2: CHUYỂN ĐỔI MIỀN TẦN SỐ VÀ CÁC BỘ LỌC TẦN SỐ (CV)\n"
        "(DCT / IDCT, Fourier DFT / IDFT, Ideal LPF, Ideal HPF, Gaussian HPF)",
        fontsize=16, fontweight='bold', y=0.985
    )

    # --------------------------------------------------------------------------
    # Hàng 1: Phần 1 - Biến đổi Cosin rời rạc (DCT & IDCT) (Slide 27)
    # --------------------------------------------------------------------------
    axes[0, 0].imshow(img_gray, cmap='gray')
    axes[0, 0].set_title("Hàng 1: [Slide 27] Ảnh gốc", fontsize=11, fontweight='bold', color='navy')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(np.log(np.abs(dct_img) + 1), cmap='gray')
    axes[0, 1].set_title("Biến đổi Cosin rời rạc (DCT)\nlog(|DCT| + 1)", fontsize=11, fontweight='bold', color='navy')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(reconstructed_dct, cmap='gray')
    axes[0, 2].set_title("Ảnh tái tạo từ IDCT\nidct2(dct_img)", fontsize=11, fontweight='bold', color='navy')
    axes[0, 2].axis('off')

    dct_diff = np.abs(img_f32 - reconstructed_dct)
    im_diff = axes[0, 3].imshow(dct_diff, cmap='hot')
    axes[0, 3].set_title(f"Sai số tuyệt đối |Gốc - IDCT|\nMax diff = {dct_max_diff:.1e}", fontsize=11, fontweight='bold', color='navy')
    axes[0, 3].axis('off')
    plt.colorbar(im_diff, ax=axes[0, 3], fraction=0.046, pad=0.04)

    # --------------------------------------------------------------------------
    # Hàng 2: Phần 2 - Biến đổi Fourier (DFT & IDFT) (Slide 28)
    # --------------------------------------------------------------------------
    axes[1, 0].imshow(img_gray, cmap='gray')
    axes[1, 0].set_title("Hàng 2: [Slide 28] Ảnh gốc", fontsize=11, fontweight='bold', color='navy')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(magnitude_spectrum, cmap='gray')
    axes[1, 1].set_title("Phổ biên độ Fourier\n20*log(|F_shift| + 1)", fontsize=11, fontweight='bold', color='navy')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(phase_spectrum, cmap='gray')
    axes[1, 2].set_title("Phổ pha Fourier\nangle(F_shift) ∈ [-π, π]", fontsize=11, fontweight='bold', color='navy')
    axes[1, 2].axis('off')

    axes[1, 3].imshow(img_reconstructed_fft, cmap='gray')
    axes[1, 3].set_title(f"Ảnh tái tạo từ IDFT\nMSE = {fft_mse:.1e}", fontsize=11, fontweight='bold', color='navy')
    axes[1, 3].axis('off')

    # --------------------------------------------------------------------------
    # Hàng 3: Phần 3 - Bộ lọc thông thấp lý tưởng (Slide 29)
    # --------------------------------------------------------------------------
    axes[2, 0].imshow(img_gray, cmap='gray')
    axes[2, 0].set_title("Hàng 3: [Slide 29] Ảnh gốc", fontsize=11, fontweight='bold', color='navy')
    axes[2, 0].axis('off')

    axes[2, 1].imshow(np.log(np.abs(fshift) + 1), cmap='gray')
    axes[2, 1].set_title("Phổ biên độ gốc\nlog(|F_shift| + 1)", fontsize=11, fontweight='bold', color='navy')
    axes[2, 1].axis('off')

    axes[2, 2].imshow(mask_ilpf * 255, cmap='gray')
    axes[2, 2].set_title(f"Mặt nạ Ideal LPF (Hình tròn)\nBán kính radius = {radius_ilpf}", fontsize=11, fontweight='bold', color='navy')
    axes[2, 2].axis('off')

    axes[2, 3].imshow(img_filtered_ilpf, cmap='gray')
    axes[2, 3].set_title("Ảnh sau lọc thông thấp (ILPF)\n(Làm mịn, có hiện tượng ringing)", fontsize=11, fontweight='bold', color='navy')
    axes[2, 3].axis('off')

    # --------------------------------------------------------------------------
    # Hàng 4: Phần 4 - Bộ lọc thông cao lý tưởng (Slide 30)
    # --------------------------------------------------------------------------
    axes[3, 0].imshow(img_gray, cmap='gray')
    axes[3, 0].set_title("Hàng 4: [Slide 30] Ảnh gốc", fontsize=11, fontweight='bold', color='navy')
    axes[3, 0].axis('off')

    axes[3, 1].imshow(np.log(np.abs(fshift) + 1), cmap='gray')
    axes[3, 1].set_title("Phổ biên độ gốc\nlog(|F_shift| + 1)", fontsize=11, fontweight='bold', color='navy')
    axes[3, 1].axis('off')

    axes[3, 2].imshow(mask_ihpf * 255, cmap='gray')
    axes[3, 2].set_title(f"Mặt nạ Ideal HPF\nBán kính radius = {radius_ihpf}", fontsize=11, fontweight='bold', color='navy')
    axes[3, 2].axis('off')

    axes[3, 3].imshow(img_filtered_ihpf, cmap='gray')
    axes[3, 3].set_title("Ảnh sau lọc thông cao (IHPF)\n(Trích xuất biên, có ringing)", fontsize=11, fontweight='bold', color='navy')
    axes[3, 3].axis('off')

    # --------------------------------------------------------------------------
    # Hàng 5: Phần 5 - Lọc thông cao Gaussian (Slide 31)
    # --------------------------------------------------------------------------
    axes[4, 0].imshow(img_gray, cmap='gray')
    axes[4, 0].set_title("Hàng 5: [Slide 31] Ảnh gốc", fontsize=11, fontweight='bold', color='navy')
    axes[4, 0].axis('off')

    axes[4, 1].imshow(np.log(np.abs(fshift) + 1), cmap='gray')
    axes[4, 1].set_title("Phổ biên độ gốc\nlog(|F_shift| + 1)", fontsize=11, fontweight='bold', color='navy')
    axes[4, 1].axis('off')

    im_h = axes[4, 2].imshow(H_ghpf, cmap='gray')
    axes[4, 2].set_title(f"Mặt nạ Gaussian HPF\nH(u,v) trơn tru, D0 = {D0}", fontsize=11, fontweight='bold', color='navy')
    axes[4, 2].axis('off')

    axes[4, 3].imshow(img_filtered_ghpf, cmap='gray')
    axes[4, 3].set_title("Ảnh sau lọc thông cao Gaussian\n(Biên mượt mà, KHÔNG ringing)", fontsize=11, fontweight='bold', color='navy')
    axes[4, 3].axis('off')

    # Lưu file duy nhất image.png theo yêu cầu
    fig.savefig(unified_output_path, bbox_inches='tight', dpi=150)
    # Đồng thời lưu một bản vào thư mục output/ để lưu trữ
    fig.savefig(os.path.join(output_dir, "image.png"), bbox_inches='tight', dpi=150)
    plt.close(fig)

    print(f"\n[THÀNH CÔNG] Đã lưu kết quả hoàn chỉnh vào file:")
    print(f" -> {unified_output_path}")
    print(f" -> {os.path.join(output_dir, 'image.png')}")
    print(f"Các ảnh chi tiết từng slide đã lưu trong thư mục: {output_dir}")
    print("=" * 75)


if __name__ == "__main__":
    main()
