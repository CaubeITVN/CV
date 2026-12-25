"""Website demo: phát hiện và nhận diện chữ tiếng Việt trong ảnh (Nhóm 04).

Chạy từ thư mục gốc repo:
    .venv/Scripts/python.exe Du_an/web/app.py
rồi mở http://127.0.0.1:8000
"""
import base64
import json
import os
import re
import sys
import threading
import unicodedata
import zipfile

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon

base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_dir)
from pipelines import METRICS_DIRS, PIPELINES, common  # noqa: E402

STATIC_DIR = os.path.join(base_dir, 'static')
VINTEXT_ZIP = os.path.join(common.DU_AN_DIR, 'data', 'raw', 'VinText.zip')
N_SAMPLES = 30
MAX_UPLOAD_MB = 20
IOU_THRESH = 0.5  # cùng ngưỡng IoU với các notebook

app = FastAPI(title='Demo nhận diện chữ tiếng Việt — Nhóm 04')
app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')


# ---------------- Ảnh mẫu: đọc thẳng từ VinText.zip (không giải nén, không phân phối lại) ----------------
class SampleStore:
    def __init__(self, zip_path):
        self.zip = zipfile.ZipFile(zip_path) if os.path.exists(zip_path) else None
        self.lock = threading.Lock()
        self.thumbs = {}
        self.ids = []
        if self.zip:
            names = sorted(n for n in self.zip.namelist()
                           if n.startswith('vintext/vintext/test_image/') and n.endswith('.jpg'))
            step = max(1, len(names) // N_SAMPLES)
            self.ids = [os.path.splitext(os.path.basename(n))[0] for n in names[::step][:N_SAMPLES]]

    def _read(self, name):
        with self.lock:
            return self.zip.read(name)

    def image(self, sid):
        if sid not in self.ids:
            raise HTTPException(404, 'Không có ảnh mẫu này.')
        buf = np.frombuffer(self._read(f'vintext/vintext/test_image/{sid}.jpg'), np.uint8)
        # Nhãn VinText khớp với điểm ảnh GỐC (chưa xoay theo EXIF) — đã kiểm tra trên 16 ảnh có thẻ xoay.
        return cv2.imdecode(buf, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)

    def labels(self, sid):
        n = int(re.sub(r'\D', '', sid))
        text = self._read(f'vintext/vintext/labels/gt_{n}.txt').decode('utf-8-sig')
        out = []
        for line in text.splitlines():
            parts = line.strip().split(',', 8)  # nội dung chữ có thể chứa dấu phẩy
            if len(parts) < 9:
                continue
            pts = np.array(parts[:8], dtype=float).reshape(4, 2)
            out.append({'polygon': pts.tolist(), 'text': parts[8], 'illegible': parts[8] == '###'})
        return out

    def thumb(self, sid):
        if sid not in self.thumbs:
            img = self.image(sid)
            h, w = img.shape[:2]
            s = 240 / max(h, w)
            img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            self.thumbs[sid] = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        return self.thumbs[sid]


samples = SampleStore(VINTEXT_ZIP)


# ---------------- Đối chiếu với nhãn (chỉ cho ảnh mẫu) — IoU đa giác + Hungarian như 3 notebook ----------------
def _to_polygon(points):
    poly = Polygon(points)
    return poly if poly.is_valid else poly.buffer(0)


def _polygon_iou(p1, p2):
    if p1.is_empty or p2.is_empty or not p1.intersects(p2):
        return 0.0
    inter = p1.intersection(p2).area
    union = p1.union(p2).area
    return inter / union if union > 0 else 0.0


def _nfc(s):
    return unicodedata.normalize('NFC', s.strip())


def match_with_gt(words, gt):
    """Ghép 1-1 Hungarian theo IoU đa giác >= 0.5, bỏ qua nhãn '###' (giống cả 3 notebook)."""
    p_cnt, g_cnt = len(words), len(gt)
    legible_idx = [j for j, g in enumerate(gt) if not g['illegible']]
    illegible_idx = [j for j, g in enumerate(gt) if g['illegible']]

    iou = np.zeros((p_cnt, g_cnt), dtype=np.float64)
    if p_cnt > 0 and g_cnt > 0:
        pred_polys = [_to_polygon(w['polygon']) for w in words]
        gt_polys = [_to_polygon(g['polygon']) for g in gt]
        pb = np.array([p.bounds if not p.is_empty else (np.nan,) * 4 for p in pred_polys], dtype=float)
        gb = np.array([g.bounds if not g.is_empty else (np.nan,) * 4 for g in gt_polys], dtype=float)
        ov = ((pb[:, None, 0] <= gb[None, :, 2]) & (gb[None, :, 0] <= pb[:, None, 2])
              & (pb[:, None, 1] <= gb[None, :, 3]) & (gb[None, :, 1] <= pb[:, None, 3]))
        for i, j in zip(*np.nonzero(ov)):
            iou[i, j] = _polygon_iou(pred_polys[i], gt_polys[j])

    matched_p = {}
    if p_cnt > 0 and legible_idx:
        sub = iou[:, legible_idx]
        rows, cols = linear_sum_assignment(-sub)
        for i, jj in zip(rows, cols):
            if sub[i, jj] >= IOU_THRESH:
                matched_p[int(i)] = legible_idx[jj]

    tp, fp, correct = 0, 0, 0
    for i, w in enumerate(words):
        if i in matched_p:
            gj = matched_p[i]
            tp += 1
            ok = _nfc(w['text']) == _nfc(gt[gj]['text'])
            correct += int(ok)
            w['match'] = 'correct' if ok else 'located'
            w['gt_text'] = gt[gj]['text']
        elif illegible_idx and iou[i, illegible_idx].max() >= IOU_THRESH:
            w['match'] = 'ignored'
        else:
            fp += 1
            w['match'] = 'false'

    n_gt = len(legible_idx)
    return {'tp': tp, 'fp': fp, 'fn': n_gt - tp, 'n_gt': n_gt, 'correct': correct}


# ---------------- API ----------------
@app.get('/')
def index():
    return FileResponse(os.path.join(STATIC_DIR, 'index.html'))


@app.get('/api/methods')
def methods():
    return [{'key': k, 'name': m.NAME, 'group': m.GROUP, 'status': m.status()} for k, m in PIPELINES.items()]


@app.get('/api/samples')
def sample_list():
    return {'available': samples.zip is not None, 'ids': samples.ids}


@app.get('/api/samples/{sid}/thumb')
def sample_thumb(sid: str):
    return Response(samples.thumb(sid), media_type='image/jpeg',
                    headers={'Cache-Control': 'max-age=86400'})


@app.get('/api/metrics')
def metrics():
    out = {}
    for key, folder in METRICS_DIRS.items():
        path = os.path.join(common.RESULTS_DIR, folder, 'metrics_summary.json')
        if not os.path.exists(path):
            path = os.path.join(common.OUTPUTS_DIR, folder, 'metrics_summary.json')
        if os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                out[key] = json.load(f)
        else:
            out[key] = None
    return out


@app.post('/api/predict')
def predict(methods: str = Form(...), file: UploadFile | None = File(None), sample: str | None = Form(None)):
    keys = [k for k in methods.split(',') if k in PIPELINES]
    if not keys:
        raise HTTPException(400, 'Chưa chọn phương pháp nào.')

    gt = None
    if sample:
        img, scale = common.limit_size(samples.image(sample))
        gt = samples.labels(sample)
        for g in gt:
            g['polygon'] = (np.array(g['polygon']) * scale).tolist()
    elif file is not None:
        data = file.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f'Ảnh lớn hơn {MAX_UPLOAD_MB} MB.')
        try:
            img, _ = common.limit_size(common.decode_upload(data))
        except ValueError as e:
            raise HTTPException(400, str(e))
    else:
        raise HTTPException(400, 'Chưa chọn ảnh.')

    results = {}
    for k in keys:
        m = PIPELINES[k]
        st = m.status()
        if not st['ready']:
            results[k] = {'ok': False, 'error': ' '.join(st['messages'])}
            continue
        try:
            r = m.run(img)
        except Exception as e:  # lỗi một phương pháp không làm hỏng các phương pháp còn lại
            results[k] = {'ok': False, 'error': f'{type(e).__name__}: {e}'}
            continue
        r['ok'] = True
        r['match'] = match_with_gt(r['words'], gt) if gt is not None else None
        results[k] = r

    jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
    return {
        'image': 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode('ascii'),
        'width': img.shape[1], 'height': img.shape[0],
        'device': common.DEVICE_LABEL, 'gt': gt, 'results': results,
    }


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host=os.environ.get('DEMO_HOST', '127.0.0.1'), port=int(os.environ.get('DEMO_PORT', '8000')))
