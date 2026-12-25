"""Phần dùng chung cho 3 pipeline của demo: đường dẫn, đọc ảnh, nắn tứ giác, VietOCR.

Các hàm cắt/nắn ảnh chép từ notebook v2/v3 để demo cho kết quả khớp lúc đánh giá.
"""
import importlib.util
import io
import math
import os
import threading
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.dirname(WEB_DIR)
DU_AN_DIR = os.path.dirname(WEB_DIR)
MODELS_DIR = os.path.join(DU_AN_DIR, 'models')
RESULTS_DIR = os.path.join(DU_AN_DIR, 'results')
OUTPUTS_DIR = os.path.join(DU_AN_DIR, 'outputs')

# Ảnh điện thoại 12–16 MP làm MSER chạy lâu; DBNet suy luận ở 1600 px, YOLO ở 1280 px.
MAX_SIDE = int(os.environ.get('DEMO_MAX_SIDE', '2000'))


def _detect_device():
    env = os.environ.get('DEMO_DEVICE')
    if env:
        return env
    try:
        import torch
        if torch.cuda.is_available():
            return 'cuda:0'
    except Exception:
        pass
    return 'cpu'


def _device_label(device):
    if device.startswith('cuda'):
        try:
            import torch
            if torch.cuda.is_available():
                return f'{device} ({torch.cuda.get_device_name(0)})'
        except Exception:
            pass
    return device


DEVICE = _detect_device()
DEVICE_LABEL = _device_label(DEVICE)


def nfc(s):
    return unicodedata.normalize('NFC', s).strip()


def resolve_model(model_name, results_rel=None):
    """Ưu tiên trọng số trong Du_an/models/; nếu chưa có thì lấy trực tiếp từ Du_an/results/."""
    p = os.path.join(MODELS_DIR, model_name)
    if os.path.exists(p):
        return p
    if results_rel:
        rp = os.path.join(RESULTS_DIR, results_rel)
        if os.path.exists(rp):
            return rp
    return None


def missing_modules(names):
    return [n for n in names if importlib.util.find_spec(n) is None]


def limit_size(bgr):
    """Thu nhỏ nếu cạnh dài > MAX_SIDE. Trả (ảnh, hệ số tỉ lệ) để co tọa độ nhãn theo."""
    h, w = bgr.shape[:2]
    s = MAX_SIDE / max(h, w)
    if s >= 1:
        return bgr, 1.0
    return cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA), s


def decode_upload(data):
    """Ảnh người dùng tải lên: xoay theo EXIF để khớp với cách trình duyệt hiển thị."""
    try:
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    except Exception as e:
        raise ValueError('Không đọc được ảnh tải lên — hãy dùng file JPG hoặc PNG.') from e
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def order_quad_angle(pts):
    """Sắp 4 đỉnh theo TL, TR, BR, BL bằng góc quanh tâm (Notebook 1 v2 & Notebook 2 v3)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0).astype(np.float32)


def order_quad_yolo(pts):
    """Sắp 4 đỉnh TL, TR, BR, BL bằng cos*sqrt(length) (Notebook 3c v3)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    if len(pts) != 4:
        pts = cv2.boxPoints(cv2.minAreaRect(pts))

    def sort_cw(p):
        c = p.mean(axis=0)
        return p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]), kind='stable')]

    pts = sort_cw(pts)
    rect = cv2.minAreaRect(pts)
    e = np.roll(pts, -1, axis=0) - pts
    if np.linalg.norm(e, axis=1).min() < 1.0 or abs(cv2.contourArea(pts)) < 0.55 * rect[1][0] * rect[1][1]:
        pts = sort_cw(cv2.boxPoints(rect).astype(np.float32))
        e = np.roll(pts, -1, axis=0) - pts
    length = np.linalg.norm(e, axis=1) + 1e-6
    cos = e[:, 0] / length
    score = np.where(cos > 0, cos * np.sqrt(length), -np.inf)
    k = int(np.argmax(score))
    return np.roll(pts, -k, axis=0).astype(np.float32)


def quad_wh(q):
    w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    return float(w), float(h)


def warp_quad(bgr, quad, pad=0, rotate_ratio=1.5, ordered=False, order_fn=order_quad_angle):
    """Nắn tứ giác chữ về ảnh chữ nhật (BGR); chữ dọc (h > rotate_ratio * w) xoay 90° ngược chiều kim đồng hồ."""
    q = np.asarray(quad, dtype=np.float32).reshape(4, 2) if ordered else order_fn(quad)
    w, h = quad_wh(q)
    w, h = max(int(round(w)), 4), max(int(round(h)), 4)
    dst = np.float32([[pad, pad], [w + pad, pad], [w + pad, h + pad], [pad, h + pad]])
    try:
        M = cv2.getPerspectiveTransform(q, dst)
        pad_i = int(math.ceil(pad))
        out = cv2.warpPerspective(bgr, M, (w + 2 * pad_i, h + 2 * pad_i),
                                  flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    except cv2.error:
        H_img, W_img = bgr.shape[:2]
        x, y, bw, bh = cv2.boundingRect(q.astype(np.int32))
        pad_i = int(math.ceil(pad))
        out = bgr[max(0, y - pad_i):min(H_img, y + bh + pad_i), max(0, x - pad_i):min(W_img, x + bw + pad_i)]
        if out.size == 0:
            return np.full((32, 32, 3), 200, dtype=np.uint8)
        return out
    if h > rotate_ratio * w:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return out


def clear_cuda_cache():
    if DEVICE.startswith('cuda'):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


# ---- VietOCR: giữ một Predictor duy nhất, nạp state_dict theo đường dẫn (tiết kiệm VRAM 4 GB) ----
VIETOCR_MODULES = ['torch', 'einops', 'vietocr']
GPU_LOCK = threading.Lock()
_vietocr = None
_vietocr_weights = None
_vietocr_lock = threading.RLock()


def get_vietocr(weights_path=None):
    global _vietocr, _vietocr_weights
    with _vietocr_lock:
        if _vietocr is None:
            from vietocr.tool.config import Cfg
            from vietocr.tool.predictor import Predictor
            cfg = Cfg.load_config_from_name('vgg_transformer')
            cfg['device'] = DEVICE
            cfg['predictor']['beamsearch'] = False
            cfg['cnn']['pretrained'] = False
            if weights_path:
                cfg['weights'] = weights_path
            _vietocr = Predictor(cfg)
            _vietocr.model.eval()
            _vietocr_weights = weights_path
        elif weights_path and weights_path != _vietocr_weights:
            import torch
            state = torch.load(weights_path, map_location='cpu', weights_only=True)
            _vietocr.model.load_state_dict(state)
            _vietocr.model.eval()
            _vietocr_weights = weights_path
        return _vietocr


def vietocr_read_batch(bgr_crops, weights_path=None, chunk=64):
    """Nhận diện danh sách ảnh crop BGR theo lô sắp xếp độ rộng (giống notebook v3)."""
    if not bgr_crops:
        return []
    from vietocr.tool.translate import resize as vo_resize
    pils = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in bgr_crops]
    with _vietocr_lock:
        model = get_vietocr(weights_path)
        ds = model.config['dataset']
        order = sorted(
            range(len(pils)),
            key=lambda i: vo_resize(pils[i].size[0], pils[i].size[1],
                                    ds['image_height'], ds['image_min_width'], ds['image_max_width'])[0],
        )
        res = [''] * len(pils)
        for s in range(0, len(order), chunk):
            idxs = order[s:s + chunk]
            outs = model.predict_batch([pils[i] for i in idxs])
            for i, t in zip(idxs, outs):
                res[i] = nfc(t)
        return res
