"""
BÀI THỰC HÀNH MỞ RỘNG BUỔI 6: GHÉP ẢNH PANORAMA (IMAGE STITCHING)
MÔN HỌC: XỬ LÝ ẢNH & THỊ GIÁC MÁY TÍNH (COMPUTER VISION)
---------------------------------------------------------------------------------
Quy trình ghép 3 ảnh phong cảnh thiên nhiên có vùng chồng lấn:
1. Phát hiện & mô tả đặc trưng SIFT trên từng cảnh (scene1, scene2, scene3)
2. So khớp đặc trưng bằng Brute-Force + NNDR (ratio = 0.70)
3. Ước lượng Homography bằng RANSAC để lọc các cặp điểm khớp đúng (inliers)
4. Ghép toàn cảnh Panorama bằng OpenCV Stitcher (multi-band blending) và cắt viền đen

Kết quả:
- Xuất ra 1 ảnh duy nhất: ket_qua_panorama.png
"""

import os
import sys
import io
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Đảm bảo in tiếng Việt trên console Windows không bị lỗi encoding Unicode
if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
plt.rcParams["axes.unicode_minus"] = False


def thu_nho_theo_chieu_rong(img, target_w=1200):
    """Thu nhỏ ảnh giữ nguyên tỷ lệ khung hình để xử lý nhanh và nét."""
    h, w = img.shape[:2]
    if w <= target_w:
        return img
    scale = target_w / float(w)
    return cv2.resize(img, (target_w, int(round(h * scale))), interpolation=cv2.INTER_AREA)


def so_khop_sift_ransac(img1_bgr, img2_bgr, ratio_thresh=0.70, max_draw=50):
    """
    Tìm cặp điểm tương đồng giữa 2 cảnh bằng SIFT + NNDR + RANSAC Homography.
    Trả về ảnh vẽ các đường nối inliers rõ nét (dày 3px) và số lượng inliers.
    """
    g1 = cv2.cvtColor(img1_bgr, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2_bgr, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(g1, None)
    kp2, des2 = sift.detectAndCompute(g2, None)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn_matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for pair in knn_matches:
        if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
            good.append(pair[0])

    # Lọc các cặp khớp hình học nhất quán bằng RANSAC Homography
    inliers = good
    if len(good) >= 4:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        _, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = [m for m, keep in zip(good, mask.ravel()) if keep]

    inliers = sorted(inliers, key=lambda x: x.distance)

    # Lọc bớt các điểm quá sát nhau để đường nối rải đều, nhìn rõ từng cặp khớp
    selected = []
    min_sep_sq = 35 * 35
    for m in inliers:
        pt1 = kp1[m.queryIdx].pt
        if all((pt1[0] - kp1[s.queryIdx].pt[0]) ** 2 + (pt1[1] - kp1[s.queryIdx].pt[1]) ** 2 >= min_sep_sq for s in selected):
            selected.append(m)
        if len(selected) >= max_draw:
            break

    # Vẽ đường nối dày để nhìn rõ trên điện thoại / Zalo
    h1, w1 = img1_bgr.shape[:2]
    h2, w2 = img2_bgr.shape[:2]
    canvas = np.zeros((max(h1, h2), w1 + w2, 3), dtype=np.uint8)
    canvas[:h1, :w1] = img1_bgr
    canvas[:h2, w1:w1 + w2] = img2_bgr

    rng = np.random.default_rng(7)
    for m in selected:
        c = tuple(int(v) for v in rng.integers(80, 255, size=3))
        pt1 = (int(round(kp1[m.queryIdx].pt[0])), int(round(kp1[m.queryIdx].pt[1])))
        pt2 = (int(round(kp2[m.trainIdx].pt[0])) + w1, int(round(kp2[m.trainIdx].pt[1])))
        cv2.circle(canvas, pt1, 7, c, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, pt2, 7, c, -1, lineType=cv2.LINE_AA)
        cv2.line(canvas, pt1, pt2, c, 3, lineType=cv2.LINE_AA)

    return canvas, len(good), len(inliers)


def cat_vien_den(pano_bgr):
    """Cắt bỏ phần viền đen thừa xung quanh ảnh Panorama sau khi biến đổi phối cảnh."""
    gray = cv2.cvtColor(pano_bgr, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pano_bgr
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return pano_bgr[y:y + h, x:x + w]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    in_dir = os.path.join(base_dir, "panorama_inputs")
    out_path = os.path.join(base_dir, "ket_qua_panorama.png")

    names = ["scene1.jpg", "scene2.jpg", "scene3.jpg"]
    imgs = []
    print("[1] Đọc 3 ảnh phong cảnh thiên nhiên có vùng chồng lấn...")
    for name in names:
        p = os.path.join(in_dir, name)
        img = cv2.imread(p)
        if img is None:
            raise FileNotFoundError(f"Không thể đọc ảnh: {p}")
        img = thu_nho_theo_chieu_rong(img, target_w=1200)
        imgs.append(img)
        print(f"    {name}: {img.shape[1]}x{img.shape[0]} px")

    print("[2] So khớp đặc trưng SIFT + RANSAC giữa các cảnh kế tiếp...")
    vis_12, good_12, inl_12 = so_khop_sift_ransac(imgs[0], imgs[1])
    print(f"    Cảnh 1 <-> Cảnh 2: {good_12} cặp NNDR, {inl_12} cặp inliers (RANSAC)")
    vis_23, good_23, inl_23 = so_khop_sift_ransac(imgs[1], imgs[2])
    print(f"    Cảnh 2 <-> Cảnh 3: {good_23} cặp NNDR, {inl_23} cặp inliers (RANSAC)")

    print("[3] Ghép toàn cảnh Panorama bằng OpenCV Stitcher (multi-band blending)...")
    stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
    status, pano = stitcher.stitch(imgs)
    if status != cv2.Stitcher_OK or pano is None:
        raise RuntimeError(f"Ghép Panorama thất bại (mã lỗi OpenCV Stitcher: {status})")

    pano_cropped = cat_vien_den(pano)
    print(f"    Kích thước ảnh Panorama sau ghép: {pano_cropped.shape[1]}x{pano_cropped.shape[0]} px")

    print("[4] Xuất 1 ảnh tổng hợp Panorama duy nhất...")
    fig = plt.figure(figsize=(22, 16), dpi=200, constrained_layout=True)
    gs = fig.add_gridspec(3, 6, height_ratios=[1.0, 1.15, 1.45])
    fig.suptitle(
        "ỨNG DỤNG SO KHỚP ẢNH: GHÉP ẢNH PANORAMA TỪ 3 CẢNH THIÊN NHIÊN",
        fontsize=20, fontweight="bold"
    )

    # Hàng 1: 3 ảnh đầu vào
    for idx, (img, label) in enumerate(zip(imgs, ["Cảnh 1 (Trái)", "Cảnh 2 (Giữa)", "Cảnh 3 (Phải)"])):
        ax = fig.add_subplot(gs[0, idx * 2:(idx + 1) * 2])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=15, fontweight="bold")
        ax.axis("off")

    # Hàng 2: Kết quả so khớp SIFT + RANSAC
    ax_m12 = fig.add_subplot(gs[1, 0:3])
    ax_m12.imshow(cv2.cvtColor(vis_12, cv2.COLOR_BGR2RGB))
    ax_m12.set_title(
        f"So khớp SIFT + RANSAC: Cảnh 1 ↔ Cảnh 2 ({inl_12} inliers, vẽ top 50)",
        fontsize=14, fontweight="bold"
    )
    ax_m12.axis("off")

    ax_m23 = fig.add_subplot(gs[1, 3:6])
    ax_m23.imshow(cv2.cvtColor(vis_23, cv2.COLOR_BGR2RGB))
    ax_m23.set_title(
        f"So khớp SIFT + RANSAC: Cảnh 2 ↔ Cảnh 3 ({inl_23} inliers, vẽ top 50)",
        fontsize=14, fontweight="bold"
    )
    ax_m23.axis("off")

    # Hàng 3: Ảnh Panorama hoàn chỉnh
    ax_pano = fig.add_subplot(gs[2, :])
    ax_pano.imshow(cv2.cvtColor(pano_cropped, cv2.COLOR_BGR2RGB))
    ax_pano.set_title(
        f"KẾT QUẢ GHÉP PANORAMA HOÀN CHỈNH ({pano_cropped.shape[1]}x{pano_cropped.shape[0]} px)",
        fontsize=16, fontweight="bold", pad=10
    )
    ax_pano.axis("off")

    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[HOÀN TẤT] Đã lưu ảnh Panorama tại: {out_path}")


if __name__ == "__main__":
    main()
