"""Phương pháp truyền thống (v2): MSER đa kênh + lọc RF + gom từ láng giềng gần nhất
→ nắn tứ giác + tự xác định cực tính + Sauvola + tách ký tự CC → HOG4/PCA + SVM + từ điển.

Tham số và thuật toán chép từ 01_MSER_HOG_SVM_v2.ipynb và results/MSER_HOG_SVM/v2/metrics_summary.json.
"""
from collections import defaultdict
import os
import threading
import time

import cv2
import numpy as np
from skimage.feature import hog as skimage_hog
from skimage.filters import threshold_sauvola

from . import common

KEY = 'mser_hog_svm'
NAME = 'MSER + HOG + SVM'
GROUP = 'Truyền thống'
SVM_FILE = 'svm_character_model.joblib'
RF_FILE = 'rf_char_filter.joblib'
SVM_REL = os.path.join('MSER_HOG_SVM', 'v2', SVM_FILE)
RF_REL = os.path.join('MSER_HOG_SVM', 'v2', RF_FILE)
REQUIRED_MODULES = ['skimage', 'sklearn', 'joblib']


class Config:
    # Phát hiện: MSER đa kênh + RF + gom từ
    RESIZE_MAX = 1280
    MSER_CHANNELS = ('gray', 'L', 'a', 'b')
    MSER_DELTA = 12
    MSER_MIN_AREA = 10
    MSER_MAX_AREA_RATIO = 0.1
    MIN_CAND_H = 5
    MIN_ASPECT_RATIO = 0.1
    MAX_ASPECT_RATIO = 10.0
    MIN_EXTENT = 0.15
    MAX_EXTENT = 0.95
    MAX_STROKE_VARIATION = 0.85
    DEDUPE_IOU = 0.7
    CONTAIN_K = 3
    RF_THR = 0.45
    LINK_GAP = 1.2
    LINK_Y_OVERLAP = 0.5
    LINK_H_RATIO = 0.4
    LINK_DELTA_E = 25.0
    LINK_SW_RATIO = 1.5
    WORD_GAP = 0.35
    MIN_MEMBERS = 2
    SINGLE_PROB = None
    ATTACH_MARKS = True
    BOX_PAD_X = 0.08
    BOX_PAD_Y = 0.12
    NMS_IOU = 0.5

    # Nhận diện: nắn crop + cực tính + Sauvola + CC + HOG4/PCA + SVM + từ điển
    REC_H = 48
    CROP_MARGIN_X = 0.04
    CROP_MARGIN_Y = 0.08
    BIN_METHOD = 'sauvola'
    SAUVOLA_WIN = 25
    SAUVOLA_K = 0.2
    MERGE_OVERLAP = 0.5
    SPLIT_RATIO = 1.2
    CHAR_SIZE = 32
    CHAR_FIT = 28
    HOG_CELL = 4
    HOG_BLOCK = 2
    HOG_NBINS = 9
    TOPK = 5
    LEX_THRESH = 0.4


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_OVO_MATS = {}
_bundle = None
_lock = threading.Lock()


def status():
    msgs = []
    missing = common.missing_modules(REQUIRED_MODULES)
    if missing:
        msgs.append('Thiếu thư viện: ' + ', '.join(missing))
    rf_path = common.resolve_model(RF_FILE, RF_REL)
    svm_path = common.resolve_model(SVM_FILE, SVM_REL)
    if rf_path is None:
        msgs.append(f'Chưa có {RF_FILE} (trong models/ hoặc results/MSER_HOG_SVM/v2/).')
    if missing or rf_path is None:
        return {'ready': False, 'mode': None, 'messages': msgs}
    if svm_path is None:
        return {'ready': True, 'mode': 'detect_only',
                'messages': [f'Chưa có {SVM_FILE} — chỉ chạy khâu phát hiện MSER + RF, chưa nhận diện.']}
    return {'ready': True, 'mode': 'full', 'messages': []}


def _apply_rf_params(p):
    if not p:
        return
    Config.RESIZE_MAX = int(p.get('resize_max', Config.RESIZE_MAX))
    Config.MSER_CHANNELS = tuple(p.get('mser_channels', Config.MSER_CHANNELS))
    Config.MSER_DELTA = int(p.get('mser_delta', Config.MSER_DELTA))
    Config.MSER_MIN_AREA = int(p.get('mser_min_area', Config.MSER_MIN_AREA))
    Config.MSER_MAX_AREA_RATIO = float(p.get('mser_max_area_ratio', Config.MSER_MAX_AREA_RATIO))
    Config.DEDUPE_IOU = float(p.get('dedupe_iou', Config.DEDUPE_IOU))
    Config.CONTAIN_K = int(p.get('contain_k', Config.CONTAIN_K))
    Config.RF_THR = float(p.get('rf_thr', Config.RF_THR))
    Config.LINK_GAP = float(p.get('link_gap', Config.LINK_GAP))
    Config.WORD_GAP = float(p.get('word_gap', Config.WORD_GAP))
    Config.LINK_DELTA_E = float(p.get('link_delta_e', Config.LINK_DELTA_E))
    Config.LINK_SW_RATIO = float(p.get('link_sw_ratio', Config.LINK_SW_RATIO))
    Config.LINK_H_RATIO = float(p.get('link_h_ratio', Config.LINK_H_RATIO))
    Config.MIN_MEMBERS = int(p.get('min_members', Config.MIN_MEMBERS))
    Config.SINGLE_PROB = p.get('single_prob', Config.SINGLE_PROB)
    Config.ATTACH_MARKS = bool(p.get('attach_marks', Config.ATTACH_MARKS))
    if 'box_pad' in p and len(p['box_pad']) == 2:
        Config.BOX_PAD_X, Config.BOX_PAD_Y = float(p['box_pad'][0]), float(p['box_pad'][1])
    Config.NMS_IOU = float(p.get('nms_iou', Config.NMS_IOU))


def _apply_svm_params(p):
    if not p:
        return
    Config.REC_H = int(p.get('rec_h', Config.REC_H))
    Config.BIN_METHOD = str(p.get('bin_method', Config.BIN_METHOD))
    Config.SPLIT_RATIO = float(p.get('split_ratio', Config.SPLIT_RATIO))
    Config.MERGE_OVERLAP = float(p.get('merge_overlap', Config.MERGE_OVERLAP))
    if 'crop_margin' in p and len(p['crop_margin']) == 2:
        Config.CROP_MARGIN_X, Config.CROP_MARGIN_Y = float(p['crop_margin'][0]), float(p['crop_margin'][1])
    if 'sauvola' in p and len(p['sauvola']) == 2:
        Config.SAUVOLA_WIN, Config.SAUVOLA_K = int(p['sauvola'][0]), float(p['sauvola'][1])
    Config.CHAR_SIZE = int(p.get('char_size', Config.CHAR_SIZE))
    Config.CHAR_FIT = int(p.get('char_fit', Config.CHAR_FIT))
    Config.TOPK = int(p.get('topk', Config.TOPK))
    Config.LEX_THRESH = p.get('lex_thresh', Config.LEX_THRESH)


def _load_models():
    global _bundle
    if _bundle is not None:
        return _bundle
    import joblib
    rf_path = common.resolve_model(RF_FILE, RF_REL)
    rf_obj = joblib.load(rf_path)
    rf_model = rf_obj['model'] if isinstance(rf_obj, dict) and 'model' in rf_obj else rf_obj
    if hasattr(rf_model, 'n_jobs'):
        rf_model.n_jobs = 1
    if isinstance(rf_obj, dict):
        _apply_rf_params(rf_obj.get('params'))

    svm_data = None
    lexicon = None
    svm_path = common.resolve_model(SVM_FILE, SVM_REL)
    if svm_path is not None:
        svm_data = joblib.load(svm_path)
        _apply_svm_params(svm_data.get('params'))
        lex_words = svm_data.get('lexicon')
        if lex_words:
            lexicon = Lexicon(lex_words, svm_data['encoder'].classes_)

    _bundle = {'rf': rf_model, 'svm': svm_data, 'lexicon': lexicon}
    return _bundle


# ---------------- Phát hiện: MSER đa kênh + RF + gom từ ----------------
def _resize_for_detection(bgr, resize_max):
    h0, w0 = bgr.shape[:2]
    s = min(1.0, resize_max / float(max(h0, w0)))
    return (cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else bgr), s


def _mser_channels(small, names):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    chans = []
    for nm in names:
        if nm == 'gray':
            chans.append(_CLAHE.apply(gray))
        elif nm in ('L', 'a', 'b'):
            ch = lab[:, :, 'Lab'.index(nm)]
            if nm != 'L':
                lo, hi = np.percentile(ch, (1, 99))
                if hi - lo < 12:
                    continue
                ch = cv2.normalize(ch, None, 0, 255, cv2.NORM_MINMAX)
            chans.append(ch)
    return gray, lab, chans


def _dedupe_idx(bb, iou_thr):
    n = len(bb)
    if n < 2:
        return np.arange(n)
    x0, y0 = bb[:, 0], bb[:, 1]
    x1, y1 = x0 + bb[:, 2], y0 + bb[:, 3]
    area = bb[:, 2] * bb[:, 3]
    cx = (x0 + x1) / 2
    oc = np.argsort(cx)
    cxs = cx[oc]
    keep = np.ones(n, bool)
    for i in np.argsort(-area):
        if not keep[i]:
            continue
        j = oc[np.searchsorted(cxs, cx[i] - bb[i, 2]):np.searchsorted(cxs, cx[i] + bb[i, 2], side='right')]
        j = j[(j != i) & keep[j]]
        if len(j) == 0:
            continue
        iw = np.clip(np.minimum(x1[i], x1[j]) - np.maximum(x0[i], x0[j]), 0, None)
        ih = np.clip(np.minimum(y1[i], y1[j]) - np.maximum(y0[i], y0[j]), 0, None)
        inter = iw * ih
        keep[j[inter / (area[i] + area[j] - inter + 1e-9) > iou_thr]] = False
    return np.nonzero(keep)[0]


def _drop_containers_idx(bb, k, tol=2):
    n = len(bb)
    if n < k + 1:
        return np.arange(n)
    x0, y0 = bb[:, 0], bb[:, 1]
    x1, y1 = x0 + bb[:, 2], y0 + bb[:, 3]
    area = bb[:, 2] * bb[:, 3]
    cx = (x0 + x1) / 2
    oc = np.argsort(cx)
    cxs = cx[oc]
    drop = np.zeros(n, bool)
    for i in range(n):
        j = oc[np.searchsorted(cxs, x0[i]):np.searchsorted(cxs, x1[i], side='right')]
        j = j[j != i]
        if len(j) < k:
            continue
        inside = ((x0[j] >= x0[i] - tol) & (x1[j] <= x1[i] + tol) & (y0[j] >= y0[i] - tol)
                  & (y1[j] <= y1[i] + tol) & (area[j] < 0.8 * area[i]))
        drop[i] = inside.sum() >= k
    return np.nonzero(~drop)[0]


def _detect_candidates(small):
    gray, lab, chans = _mser_channels(small, Config.MSER_CHANNELS)
    h_img, w_img = gray.shape
    mser = cv2.MSER_create(int(Config.MSER_DELTA), int(Config.MSER_MIN_AREA),
                           int(Config.MSER_MAX_AREA_RATIO * h_img * w_img))
    regs, bbs = [], []
    for ch in chans:
        r, b = mser.detectRegions(ch)
        if len(r):
            regs.extend(r)
            bbs.append(np.asarray(b).reshape(-1, 4))
    empty = {'box': np.zeros((0, 4), np.float32), 'sw': np.zeros(0, np.float32),
             'lab': np.zeros((0, 3), np.float32), 'feats': np.zeros((0, 334), np.float32)}
    if not regs:
        return empty
    bb = np.vstack(bbs).astype(np.float32)
    area = np.array([len(r) for r in regs], np.float32)
    w, h = bb[:, 2], bb[:, 3]
    ar, ext = h / np.maximum(w, 1), area / np.maximum(w * h, 1)
    ok = ((h >= Config.MIN_CAND_H) & (w >= 2)
          & (ar >= Config.MIN_ASPECT_RATIO) & (ar <= Config.MAX_ASPECT_RATIO)
          & (ext >= Config.MIN_EXTENT) & (ext <= Config.MAX_EXTENT))
    idx = np.nonzero(ok)[0]
    idx = idx[_dedupe_idx(bb[idx], Config.DEDUPE_IOU)]
    idx = idx[_drop_containers_idx(bb[idx], Config.CONTAIN_K)]
    ii = cv2.integral((cv2.Canny(gray, 50, 150) > 0).astype(np.uint8))

    boxes, sws, labs, feats = [], [], [], []
    for i in idx:
        pts = regs[i]
        x, y, bw, bh = (int(v) for v in bb[i])
        sub = np.zeros((bh + 2, bw + 2), np.uint8)
        sub[pts[:, 1] - y + 1, pts[:, 0] - x + 1] = 1
        dist = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        sv = dist[sub > 0]
        m_sw, s_sw = float(sv.mean()), float(sv.std())
        if m_sw <= 0 or s_sw / m_sw > Config.MAX_STROKE_VARIATION:
            continue
        a = float(len(pts))
        solidity = a / max(cv2.contourArea(cv2.convexHull(pts.reshape(-1, 1, 2))), 1.0)
        nb, _ = cv2.connectedComponents((1 - sub).astype(np.uint8), connectivity=4)
        holes = max(0, nb - 2)
        e = int(ii[y + bh, x + bw]) - int(ii[y, x + bw]) - int(ii[y + bh, x]) + int(ii[y, x])
        m24 = cv2.resize(sub[1:-1, 1:-1] * 255, (24, 24), interpolation=cv2.INTER_AREA)
        hf = skimage_hog(m24, orientations=9, pixels_per_cell=(6, 6), cells_per_block=(2, 2),
                         block_norm='L2-Hys', feature_vector=True)
        geo = [np.log(bh), np.log(bw), bh / h_img, bh / bw, a / (bw * bh),
               solidity, holes, m_sw / bh, s_sw / m_sw, e / (bw * bh)]
        lm = lab[pts[:, 1], pts[:, 0]].mean(0)
        boxes.append((x, y, bw, bh))
        sws.append(m_sw)
        labs.append((lm[0] * 100 / 255, lm[1] - 128, lm[2] - 128))
        feats.append(np.concatenate([hf, geo]))
    if not boxes:
        return empty
    return {'box': np.array(boxes, np.float32), 'sw': np.array(sws, np.float32),
            'lab': np.array(labs, np.float32), 'feats': np.array(feats, np.float32)}


def _expand_quad(q, mx, my):
    tl, tr, br, bl = q
    w, h = common.quad_wh(q)
    if w < 1e-3 or h < 1e-3:
        return q.copy()
    u = ((tr - tl) + (br - bl)) / (2 * w)
    v = ((bl - tl) + (br - tr)) / (2 * h)
    dx, dy = mx * h * u, my * h * v
    return np.array([tl - dx - dy, tr + dx - dy, br + dx + dy, bl - dx + dy], np.float32)


def _nms_boxes(boxes, scores, iou_thr):
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    x0, y0 = b[:, 0], b[:, 1]
    x1, y1 = x0 + b[:, 2], y0 + b[:, 3]
    area = b[:, 2] * b[:, 3]
    order = np.argsort(-np.asarray(scores), kind='stable')
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        if not len(rest):
            break
        iw = np.clip(np.minimum(x1[i], x1[rest]) - np.maximum(x0[i], x0[rest]), 0, None)
        ih = np.clip(np.minimum(y1[i], y1[rest]) - np.maximum(y0[i], y0[rest]), 0, None)
        inter = iw * ih
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou_thr]
    return keep


def _group_words(cand, scale, orig_shape):
    boxes_all, prob = cand['box'], cand['prob']
    keep = np.nonzero(prob >= Config.RF_THR)[0]
    if len(keep) == 0:
        return []
    b = boxes_all[keep]
    x0, y0, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x1, y1, cx, cy = x0 + w, y0 + h, x0 + w / 2, y0 + h / 2
    sw, lab, pr = cand['sw'][keep], cand['lab'][keep], prob[keep]
    n = len(keep)
    order = np.argsort(x0, kind='stable')
    x0s = x0[order]
    reach = Config.LINK_GAP * (1 + 1 / Config.LINK_H_RATIO) / 2
    nxt, ngap = np.full(n, -1), np.full(n, np.inf)
    for i in range(n):
        js = order[np.searchsorted(x0s, x0[i], 'right'):np.searchsorted(x0s, x1[i] + reach * h[i], 'right')]
        if len(js) == 0:
            continue
        gap = x0[js] - x1[i]
        ok = (gap <= Config.LINK_GAP * (h[i] + h[js]) / 2) & (gap >= -0.3 * np.minimum(w[i], w[js])) & (cx[js] > cx[i])
        ok &= (np.minimum(y1[i], y1[js]) - np.maximum(y0[i], y0[js])) >= Config.LINK_Y_OVERLAP * np.minimum(h[i], h[js])
        ok &= np.minimum(h[i], h[js]) >= Config.LINK_H_RATIO * np.maximum(h[i], h[js])
        ok &= np.linalg.norm(lab[js] - lab[i], axis=1) < Config.LINK_DELTA_E
        ok &= np.maximum(sw[i], sw[js]) < Config.LINK_SW_RATIO * np.minimum(sw[i], sw[js])
        if ok.any():
            cj, g = js[ok], gap[ok]
            t = int(np.argmin(np.maximum(g, 0) + 0.5 * np.abs(cy[cj] - cy[i])))
            nxt[i], ngap[i] = cj[t], g[t]
    prv = np.full(n, -1)
    for i in np.argsort(ngap):
        j = nxt[i]
        if j < 0:
            continue
        if prv[j] < 0:
            prv[j] = i
        else:
            nxt[i] = -1
    chains = []
    for s_idx in np.nonzero(prv < 0)[0]:
        ch = [s_idx]
        while nxt[ch[-1]] >= 0:
            ch.append(nxt[ch[-1]])
        hmed = np.median(h[ch])
        cur = [ch[0]]
        for a_, b_ in zip(ch[:-1], ch[1:]):
            if x0[b_] - x1[a_] > Config.WORD_GAP * hmed:
                chains.append(cur)
                cur = []
            cur.append(b_)
        chains.append(cur)

    ax0, ay0, aw, ah = boxes_all[:, 0], boxes_all[:, 1], boxes_all[:, 2], boxes_all[:, 3]
    acx = ax0 + aw / 2
    h_orig, w_orig = orig_shape[:2]
    words = []
    for m in chains:
        m = np.array(m)
        if len(m) < Config.MIN_MEMBERS and not (
            Config.SINGLE_PROB is not None and len(m) == 1 and pr[m[0]] >= Config.SINGLE_PROB and h[m[0]] >= 8
        ):
            continue
        pts = [np.stack([x0[m], y0[m]], 1), np.stack([x1[m], y0[m]], 1),
               np.stack([x1[m], y1[m]], 1), np.stack([x0[m], y1[m]], 1)]
        if Config.ATTACH_MARKS:
            hm = float(np.median(h[m]))
            wx0, wx1, wy0 = x0[m].min(), x1[m].max(), y0[m].min()
            sel = ((ah < 0.6 * hm) & (aw < 1.2 * hm) & (acx >= wx0) & (acx <= wx1)
                   & (ay0 + ah <= wy0 + 0.4 * hm) & (ay0 >= wy0 - 0.8 * hm)
                   & (np.linalg.norm(cand['lab'] - lab[m].mean(0), axis=1) < Config.LINK_DELTA_E))
            if sel.any():
                pts.append(np.stack([ax0[sel], ay0[sel]], 1))
                pts.append(np.stack([ax0[sel] + aw[sel], ay0[sel] + ah[sel]], 1))
        rect = cv2.minAreaRect(np.vstack(pts).astype(np.float32))
        if min(rect[1]) < 1:
            continue
        q = _expand_quad(common.order_quad_angle(cv2.boxPoints(rect)), Config.BOX_PAD_X, Config.BOX_PAD_Y) / scale
        bx0 = max(0, int(np.floor(q[:, 0].min())))
        by0 = max(0, int(np.floor(q[:, 1].min())))
        bx1 = min(w_orig, int(np.ceil(q[:, 0].max())))
        by1 = min(h_orig, int(np.ceil(q[:, 1].max())))
        if bx1 - bx0 < 3 or by1 - by0 < 3:
            continue
        words.append({'points': q.astype(np.float64).round(1).tolist(),
                      'bbox': (bx0, by0, bx1 - bx0, by1 - by0),
                      'score': float(pr[m].mean()), 'n': int(len(m))})
    keep_idx = _nms_boxes([w['bbox'] for w in words], [w['score'] * min(w['n'], 5) for w in words], Config.NMS_IOU)
    return [words[i] for i in keep_idx]


# ---------------- Nhận diện: nắn crop + Sauvola + CC + HOG4/PCA + SVM + từ điển ----------------
def _rectify_crop(gray, quad):
    q = _expand_quad(common.order_quad_angle(quad), Config.CROP_MARGIN_X, Config.CROP_MARGIN_Y)
    w, h = common.quad_wh(q)
    if w < 2 or h < 2:
        return None
    h_img, w_img = gray.shape[:2]
    x0, y0 = max(0, int(np.floor(q[:, 0].min()))), max(0, int(np.floor(q[:, 1].min())))
    x1, y1 = min(w_img, int(np.ceil(q[:, 0].max())) + 1), min(h_img, int(np.ceil(q[:, 1].max())) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    roi = gray[y0:y1, x0:x1]
    out_h = Config.REC_H
    if h > 2 * out_h:
        roi = cv2.GaussianBlur(roi, (0, 0), 0.4 * h / out_h)
    q = q - np.array([x0, y0], np.float32)
    out_w = int(np.clip(round(out_h * w / h), 8, out_h * 40))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    m = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(roi, m, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _normalize_polarity(gray):
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b = max(2, gray.shape[0] // 12)
    border = np.concatenate([gray[:b].ravel(), gray[-b:].ravel(), gray[:, :b].ravel(), gray[:, -b:].ravel()])
    bright = float(np.mean(border > t))
    if abs(bright - 0.5) < 0.15:
        bright = 1.0 if np.mean(gray > t) > 0.5 else 0.0
    return gray if bright >= 0.5 else 255 - gray


def _binarize(gray_dark_text):
    g = cv2.GaussianBlur(gray_dark_text, (3, 3), 0)
    if int(g.max()) - int(g.min()) < 15:
        return np.zeros(g.shape, bool)
    if Config.BIN_METHOD == 'sauvola':
        return g < threshold_sauvola(g, window_size=Config.SAUVOLA_WIN, k=Config.SAUVOLA_K)
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return g <= t


def _split_mask(sub, ox, oy, limit, n_cc):
    rows, cols = np.nonzero(sub.any(1))[0], np.nonzero(sub.any(0))[0]
    if len(rows) == 0:
        return []
    sub = sub[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    ox, oy = ox + int(cols[0]), oy + int(rows[0])
    h, w = sub.shape
    if w <= limit or w < 6:
        return [{'box': (ox, oy, ox + w, oy + h), 'mask': sub, 'n_cc': n_cc}]
    vpp = sub.sum(0)
    a, b = int(0.25 * w), int(0.75 * w) + 1
    cut = a + int(np.argmin(vpp[a:b]))
    return _split_mask(sub[:, :cut], ox, oy, limit, 1) + _split_mask(sub[:, cut:], ox + cut, oy, limit, 1)


def _segment_characters(mask):
    h_m, w_m = mask.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < 5:
            continue
        touch = x == 0 or y == 0 or x + w >= w_m or y + h >= h_m
        if touch and (h >= 0.9 * h_m or w >= 0.5 * w_m):
            continue
        comps.append([x, x + w, y, y + h, [i]])
    if not comps:
        return []
    comps.sort(key=lambda c: c[0])
    groups = []
    for c in comps:
        if groups:
            g = groups[-1]
            ov = min(g[1], c[1]) - max(g[0], c[0])
            if ov >= Config.MERGE_OVERLAP * min(g[1] - g[0], c[1] - c[0]):
                g[0], g[1] = min(g[0], c[0]), max(g[1], c[1])
                g[2], g[3] = min(g[2], c[2]), max(g[3], c[3])
                g[4] += c[4]
                continue
        groups.append(c)

    hmax = max(g[3] - g[2] for g in groups)
    band_top = min(g[2] for g in groups)
    big = [g for g in groups if g[3] - g[2] >= 0.35 * hmax]
    if big and len(big) < len(groups):
        kept = []
        for g in groups:
            is_mark = g[3] - g[2] < 0.35 * hmax and (g[2] + g[3]) / 2 < band_top + 0.4 * hmax
            if not is_mark:
                kept.append(g)
                continue
            cx = (g[0] + g[1]) / 2
            j = min(big, key=lambda b: abs((b[0] + b[1]) / 2 - cx))
            if abs((j[0] + j[1]) / 2 - cx) <= 0.6 * hmax:
                j[0], j[1] = min(j[0], g[0]), max(j[1], g[1])
                j[2], j[3] = min(j[2], g[2]), max(j[3], g[3])
                j[4] += g[4]
            else:
                kept.append(g)
        groups = kept

    out = []
    for g in groups:
        sub = np.isin(lab[g[2]:g[3], g[0]:g[1]], g[4])
        out += _split_mask(sub, g[0], g[2], Config.SPLIT_RATIO * hmax, len(g[4]))
    out.sort(key=lambda d: d['box'][0])
    return out


def _char_features(groups, h_img):
    s_sz, fit = Config.CHAR_SIZE, Config.CHAR_FIT
    hogs, geos = [], []
    for g in groups:
        m = g['mask']
        h, w = m.shape
        scale = fit / max(h, w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        im = cv2.resize(m.astype(np.uint8) * 255, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((s_sz, s_sz), np.uint8)
        py, px = (s_sz - nh) // 2, (s_sz - nw) // 2
        canvas[py:py + nh, px:px + nw] = im
        hogs.append(skimage_hog(canvas, orientations=Config.HOG_NBINS,
                                pixels_per_cell=(Config.HOG_CELL, Config.HOG_CELL),
                                cells_per_block=(Config.HOG_BLOCK, Config.HOG_BLOCK),
                                block_norm='L2-Hys', feature_vector=True))
        _, y0, _, y1 = g['box']
        geos.append([h / h_img, y0 / h_img, y1 / h_img, w / max(h, 1), min(g['n_cc'], 3) / 3.0, float(m.mean())])
    return np.asarray(hogs, np.float32), np.asarray(geos, np.float32)


def _ovo_scores(svm, x):
    svm.decision_function_shape = 'ovo'
    d = svm.decision_function(x)
    n = len(svm.classes_)
    if n == 2:
        d = d.reshape(-1)
        return np.stack([-d, d], 1)
    if n not in _OVO_MATS:
        ii, jj = np.triu_indices(n, 1)
        a = np.zeros((len(ii), n), np.float32)
        a[np.arange(len(ii)), ii], a[np.arange(len(ii)), jj] = 1, -1
        _OVO_MATS[n] = (a, (a > 0).astype(np.float32), (a < 0).astype(np.float32))
    a, apos, aneg = _OVO_MATS[n]
    d = d.astype(np.float32)
    win = (d >= 0).astype(np.float32)
    conf = d @ a
    return win @ apos + (1 - win) @ aneg + conf / (3 * (np.abs(conf) + 1))


def _softmax_rows(d, t):
    z = d * t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _low1(c):
    low = c.lower()
    return low if len(low) == 1 else c


class Lexicon:
    """Từ điển chữ thường; DP Levenshtein vector hoá theo top-k xác suất ký tự (Notebook 1 v2)."""

    def __init__(self, words_freq, classes):
        words_freq = [(w, f) for w, f in words_freq if w]
        chars = sorted({ch for w, _ in words_freq for ch in w} | {_low1(c) for c in classes})
        self.alpha = {ch: i for i, ch in enumerate(chars)}
        self.cls2low = np.array([self.alpha[_low1(c)] for c in classes], np.int64)
        tmp = defaultdict(list)
        for w, f in words_freq:
            tmp[len(w)].append((w, f))
        self.by_len = {
            L: (np.array([[self.alpha[ch] for ch in w] for w, _ in lst], np.int64),
                [w for w, _ in lst], np.log1p(np.array([f for _, f in lst], np.float32)))
            for L, lst in tmp.items()
        }

    def best(self, top, topp):
        L = top.shape[0]
        sub = np.ones((L, len(self.alpha)), np.float32)
        for i in range(L):
            np.subtract.at(sub[i], self.cls2low[top[i]], topp[i])
        sub = np.clip(sub, 0.0, 1.0)
        best_d, best_w = np.inf, None
        for lc in (L - 1, L, L + 1):
            if lc not in self.by_len:
                continue
            codes, words, lf = self.by_len[lc]
            prev = np.tile(np.arange(lc + 1, dtype=np.float32), (len(codes), 1))
            for i in range(L):
                sc = sub[i][codes]
                cur = np.empty_like(prev)
                cur[:, 0] = i + 1
                for j in range(1, lc + 1):
                    cur[:, j] = np.minimum(np.minimum(prev[:, j], cur[:, j - 1]) + 1.0,
                                           prev[:, j - 1] + sc[:, j - 1])
                prev = cur
            d = prev[:, lc] / max(L, lc)
            k = int(np.argmin(d - 1e-4 * lf))
            if d[k] < best_d:
                best_d, best_w = float(d[k]), words[k]
        return best_d, best_w


def _restore_case(word, raw):
    letters = [c for c in raw if c.isalpha()]
    if not letters or not word:
        return word
    if np.mean([c.isupper() for c in letters]) >= 0.6:
        return word.upper()
    if letters[0].isupper():
        return word[0].upper() + word[1:]
    return word


def _recognize_word(svm_bundle, lexicon, gray, quad):
    rect = _rectify_crop(gray, quad)
    if rect is None:
        return ''
    mask = _binarize(_normalize_polarity(rect))
    groups = _segment_characters(mask)
    if not groups:
        return ''
    hogs, geos = _char_features(groups, mask.shape[0])
    a = svm_bundle['pca'].transform(svm_bundle['hog_scaler'].transform(hogs))
    b = svm_bundle['geo_scaler'].transform(geos) * svm_bundle['params']['geo_weight']
    feats = np.hstack([a, b]).astype(np.float32)
    probs = _softmax_rows(_ovo_scores(svm_bundle['model'], feats), svm_bundle['params']['softmax_t'])
    k = min(Config.TOPK, probs.shape[1])
    top = np.argsort(-probs, 1)[:, :k]
    topp = np.take_along_axis(probs, top, 1).astype(np.float32)
    raw = ''.join(svm_bundle['encoder'].classes_[top[:, 0]])
    if Config.LEX_THRESH is None or lexicon is None or not raw or any(ch.isdigit() for ch in raw):
        return common.nfc(raw)
    d, w = lexicon.best(top, topp)
    if w is not None and d <= Config.LEX_THRESH:
        return common.nfc(_restore_case(w, raw))
    return common.nfc(raw)


def run(bgr):
    with _lock:
        models = _load_models()
        rf, svm, lex = models['rf'], models['svm'], models['lexicon']

        t0 = time.perf_counter()
        small, scale = _resize_for_detection(bgr, Config.RESIZE_MAX)
        cand = _detect_candidates(small)
        cand['prob'] = (rf.predict_proba(cand['feats'])[:, 1].astype(np.float32)
                        if len(cand['box']) else np.zeros(0, np.float32))
        boxes = _group_words(cand, scale, bgr.shape)
        t1 = time.perf_counter()

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        words = []
        for w_info in boxes:
            text = _recognize_word(svm, lex, gray, w_info['points']) if svm is not None else ''
            words.append({'polygon': w_info['points'], 'text': text, 'score': w_info['score']})
        t2 = time.perf_counter()

    notes = [] if svm is not None else status()['messages']
    return {'words': words, 'notes': notes,
            'timings': {'detect_ms': (t1 - t0) * 1000, 'recognize_ms': (t2 - t1) * 1000,
                        'total_ms': (t2 - t0) * 1000}}
