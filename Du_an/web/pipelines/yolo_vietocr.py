"""Phương pháp hiện đại 2 (v3): YOLOv8s-OBB (hộp xoay) → nắn tứ giác → VietOCR fine-tuned.

Tham số suy luận và cách nắn ảnh chép từ 03c_YOLOv8OBB_VietOCR_v3.ipynb
và results/YOLO_VietOCR/v3/metrics_summary.json.
"""
import os
import threading
import time

from . import common

KEY = 'yolo_vietocr'
NAME = 'YOLOv8-OBB + VietOCR'
GROUP = 'Hiện đại 2'
MODEL_FILE = 'best.pt'
VIETOCR_FILE = 'vietocr_yolo.pth'
MODEL_REL = os.path.join('YOLO_VietOCR', 'v3', 'best.pt')
VIETOCR_REL = os.path.join('YOLO_VietOCR', 'v3', 'vietocr_finetuned.pth')
REQUIRED_MODULES = ['ultralytics'] + common.VIETOCR_MODULES

IMG_SIZE = 1280
CONF_THRESH = 0.50
IOU_NMS_THRESH = 0.30
MAX_DET = 600
BOX_PADDING = 2
ROTATE_RATIO = 1.5

_model = None
_lock = threading.Lock()


def status():
    msgs = []
    missing = common.missing_modules(dict.fromkeys(REQUIRED_MODULES))
    if missing:
        msgs.append('Thiếu thư viện: ' + ', '.join(missing))
    if common.resolve_model(MODEL_FILE, MODEL_REL) is None:
        msgs.append(f'Chưa có {MODEL_FILE} (trong models/ hoặc results/YOLO_VietOCR/v3/).')
    if common.resolve_model(VIETOCR_FILE, VIETOCR_REL) is None:
        msgs.append(f'Chưa có {VIETOCR_FILE} (trong models/ hoặc results/YOLO_VietOCR/v3/vietocr_finetuned.pth).')
    return {'ready': not msgs, 'mode': 'full' if not msgs else None, 'messages': msgs}


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(common.resolve_model(MODEL_FILE, MODEL_REL))
    return _model


def run(bgr):
    vietocr_path = common.resolve_model(VIETOCR_FILE, VIETOCR_REL)
    with _lock, common.GPU_LOCK:
        try:
            model = _get_model()
            common.get_vietocr(vietocr_path)

            t0 = time.perf_counter()
            pred = model.predict(source=bgr, conf=CONF_THRESH, iou=IOU_NMS_THRESH, imgsz=IMG_SIZE,
                                 max_det=MAX_DET, verbose=False, device=common.DEVICE)[0]
            dets = []
            if pred.obb is not None and len(pred.obb) > 0:
                polys = pred.obb.xyxyxyxy.cpu().numpy()
                confs = pred.obb.conf.cpu().numpy()
                for p, c in zip(polys, confs):
                    dets.append((common.order_quad_yolo(p), float(c)))
            t1 = time.perf_counter()

            crops = [
                common.warp_quad(bgr, q, pad=BOX_PADDING, rotate_ratio=ROTATE_RATIO, ordered=True)
                for q, _ in dets
            ]
            texts = common.vietocr_read_batch(crops, weights_path=vietocr_path)
            words = [{'polygon': q.tolist(), 'text': t, 'score': conf}
                     for (q, conf), t in zip(dets, texts)]
            t2 = time.perf_counter()
        finally:
            common.clear_cuda_cache()

    return {'words': words, 'notes': [],
            'timings': {'detect_ms': (t1 - t0) * 1000, 'recognize_ms': (t2 - t1) * 1000,
                        'total_ms': (t2 - t0) * 1000}}
