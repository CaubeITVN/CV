"""Phương pháp hiện đại 1 (v3): DBNet (ResNet-50 + FPN, init MMOCR ICDAR2015) → nắn tứ giác → VietOCR fine-tuned.

Kiến trúc, tiền xử lý, hậu xử lý và tham số chép từ 02_DBNet_VietOCR_v3.ipynb
và results/DBNet_VietOCR/v3/metrics_summary.json.
"""
import gc
import math
import os
import threading
import time

import cv2
import numpy as np

from . import common

KEY = 'dbnet_vietocr'
NAME = 'DBNet + VietOCR'
GROUP = 'Hiện đại 1'
MODEL_FILE = 'best_dbnet.pth'
VIETOCR_FILE = 'vietocr_dbnet.pth'
MODEL_REL = os.path.join('DBNet_VietOCR', 'v3', 'best_dbnet.pth')
VIETOCR_REL = os.path.join('DBNet_VietOCR', 'v3', 'vietocr_finetuned.pth')
REQUIRED_MODULES = ['torch', 'torchvision', 'pyclipper'] + common.VIETOCR_MODULES


class Config:
    INFER_SIZE = 1600
    INFER_SIZE_FALLBACK = 1280
    K_FACTOR = 50.0
    PROB_THRESH = 0.40
    BOX_THRESH = 0.65
    EXPAND_RATIO = 1.9
    MAX_CANDIDATES = 1000
    MIN_BOX_SIDE = 8
    DET_CROP_PAD = 0
    ROTATE_RATIO = 1.5
    FP16_INFER = True


_model = None
_lock = threading.Lock()
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def status():
    msgs = []
    missing = common.missing_modules(dict.fromkeys(REQUIRED_MODULES))
    if missing:
        msgs.append('Thiếu thư viện: ' + ', '.join(missing))
    if common.resolve_model(MODEL_FILE, MODEL_REL) is None:
        msgs.append(f'Chưa có {MODEL_FILE} (trong models/ hoặc results/DBNet_VietOCR/v3/).')
    if common.resolve_model(VIETOCR_FILE, VIETOCR_REL) is None:
        msgs.append(f'Chưa có {VIETOCR_FILE} (trong models/ hoặc results/DBNet_VietOCR/v3/vietocr_finetuned.pth).')
    return {'ready': not msgs, 'mode': 'full' if not msgs else None, 'messages': msgs}


def _build_model():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision.models as models

    class FPN(nn.Module):
        def __init__(self, in_channels=(256, 512, 1024, 2048), inner_channels=256):
            super().__init__()
            self.in5 = nn.Conv2d(in_channels[3], inner_channels, 1, bias=False)
            self.in4 = nn.Conv2d(in_channels[2], inner_channels, 1, bias=False)
            self.in3 = nn.Conv2d(in_channels[1], inner_channels, 1, bias=False)
            self.in2 = nn.Conv2d(in_channels[0], inner_channels, 1, bias=False)
            self.out5 = nn.Conv2d(inner_channels, inner_channels // 4, 3, padding=1, bias=False)
            self.out4 = nn.Conv2d(inner_channels, inner_channels // 4, 3, padding=1, bias=False)
            self.out3 = nn.Conv2d(inner_channels, inner_channels // 4, 3, padding=1, bias=False)
            self.out2 = nn.Conv2d(inner_channels, inner_channels // 4, 3, padding=1, bias=False)

        def forward(self, features):
            c2, c3, c4, c5 = features
            p5 = self.in5(c5)
            p4 = self.in4(c4) + F.interpolate(p5, size=c4.shape[2:], mode='nearest')
            p3 = self.in3(c3) + F.interpolate(p4, size=c3.shape[2:], mode='nearest')
            p2 = self.in2(c2) + F.interpolate(p3, size=c2.shape[2:], mode='nearest')
            p5 = F.interpolate(self.out5(p5), size=c2.shape[2:], mode='bilinear', align_corners=False)
            p4 = F.interpolate(self.out4(p4), size=c2.shape[2:], mode='bilinear', align_corners=False)
            p3 = F.interpolate(self.out3(p3), size=c2.shape[2:], mode='bilinear', align_corners=False)
            return torch.cat([p5, p4, p3, self.out2(p2)], dim=1)

    def _branch(c):
        return nn.Sequential(
            nn.Conv2d(c, c // 4, 3, padding=1, bias=False), nn.BatchNorm2d(c // 4), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c // 4, c // 4, 2, 2), nn.BatchNorm2d(c // 4), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c // 4, 1, 2, 2), nn.Sigmoid())

    class DBHead(nn.Module):
        def __init__(self, in_channels=256, k=50.0):
            super().__init__()
            self.k = k
            self.prob_head = _branch(in_channels)
            self.thresh_head = _branch(in_channels)

        def forward(self, fuse):
            prob = self.prob_head(fuse)
            thresh = self.thresh_head(fuse)
            binary = torch.reciprocal(1.0 + torch.exp(-self.k * (prob - thresh)))
            return prob.squeeze(1), thresh.squeeze(1), binary.squeeze(1)

    class DBNetResNet50(nn.Module):
        def __init__(self):
            super().__init__()
            base = models.resnet50(weights=None)
            self.conv1, self.bn1, self.relu, self.maxpool = base.conv1, base.bn1, base.relu, base.maxpool
            self.layer1, self.layer2, self.layer3, self.layer4 = base.layer1, base.layer2, base.layer3, base.layer4
            self.fpn = FPN()
            self.head = DBHead(256, k=Config.K_FACTOR)

        def features(self, x):
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            c2 = self.layer1(x)
            c3 = self.layer2(c2)
            c4 = self.layer3(c3)
            c5 = self.layer4(c4)
            return [c2, c3, c4, c5]

        def forward(self, x):
            prob, thresh, binary = self.head(self.fpn(self.features(x)))
            return {'prob': prob, 'thresh': thresh, 'binary': binary}

    model = DBNetResNet50()
    state = torch.load(common.resolve_model(MODEL_FILE, MODEL_REL), map_location='cpu', weights_only=True)
    state = {k.removeprefix('module.'): v for k, v in state.items()}
    model.load_state_dict(state)
    return model.to(common.DEVICE).eval()


def _get_model():
    global _model
    if _model is None:
        _model = _build_model()
    return _model


def _resize_pad32(rgb, size):
    h, w = rgb.shape[:2]
    scale = size / float(max(h, w))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    ph, pw = int(math.ceil(nh / 32.0) * 32), int(math.ceil(nw / 32.0) * 32)
    canvas = np.zeros((ph, pw, 3), dtype=np.uint8)
    canvas[:nh, :nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return canvas, scale


def _predict_prob(model, bgr, size):
    import torch
    use_cuda = common.DEVICE.startswith('cuda') and torch.cuda.is_available()
    img, scale = _resize_pad32(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), size)
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    x_t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).float().to(common.DEVICE)
    with torch.inference_mode(), torch.autocast(device_type='cuda', dtype=torch.float16,
                                                enabled=bool(Config.FP16_INFER and use_cuda)):
        prob = model.head.prob_head(model.fpn(model.features(x_t)))
    return prob[0, 0].float().cpu().numpy(), scale


def _box_score_fast(prob_map, contour):
    h, w = prob_map.shape[:2]
    x0 = int(np.clip(contour[:, 0].min(), 0, w - 1))
    x1 = int(np.clip(contour[:, 0].max(), 0, w - 1))
    y0 = int(np.clip(contour[:, 1].min(), 0, h - 1))
    y1 = int(np.clip(contour[:, 1].max(), 0, h - 1))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    cv2.fillPoly(mask, [(contour - np.array([x0, y0])).astype(np.int32)], 1)
    return cv2.mean(prob_map[y0:y1 + 1, x0:x1 + 1].astype(np.float32), mask)[0]


def _unshrink_polygon(polygon, expand_ratio):
    import pyclipper
    poly = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    length = cv2.arcLength(poly, True)
    if length == 0:
        return None
    distance = abs(cv2.contourArea(poly)) * expand_ratio / length
    pco = pyclipper.PyclipperOffset()
    pco.AddPath([tuple(p) for p in np.round(poly).astype(np.int64).tolist()],
                pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = pco.Execute(distance)
    if not expanded:
        return None
    return np.array(max(expanded, key=len))


def postprocess_dbnet(prob_map, scale, orig_shape):
    h_orig, w_orig = orig_shape[:2]
    binary = (prob_map > Config.PROB_THRESH).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if len(c) >= 4]
    contours.sort(key=cv2.contourArea, reverse=True)

    results = []
    for cnt in contours[:Config.MAX_CANDIDATES]:
        c = cnt.reshape(-1, 2)
        score = _box_score_fast(prob_map, c)
        if score < Config.BOX_THRESH:
            continue
        expanded = _unshrink_polygon(c, Config.EXPAND_RATIO)
        if expanded is None or len(expanded) < 3:
            continue
        poly = expanded.astype(np.float32) / scale
        poly[:, 0] = np.clip(poly[:, 0], 0, w_orig - 1)
        poly[:, 1] = np.clip(poly[:, 1], 0, h_orig - 1)
        quad = cv2.boxPoints(cv2.minAreaRect(poly))
        quad[:, 0] = np.clip(quad[:, 0], 0, w_orig - 1)
        quad[:, 1] = np.clip(quad[:, 1], 0, h_orig - 1)
        _, _, bw, bh = cv2.boundingRect(np.round(poly).astype(np.int32))
        if bw >= Config.MIN_BOX_SIDE and bh >= Config.MIN_BOX_SIDE:
            results.append({'polygon': np.round(poly).astype(np.int32), 'quad': quad.astype(np.float32),
                            'score': float(score)})
    return results


def run(bgr):
    import torch
    vietocr_path = common.resolve_model(VIETOCR_FILE, VIETOCR_REL)
    notes = []
    with _lock, common.GPU_LOCK:
        try:
            model = _get_model()
            common.get_vietocr(vietocr_path)

            t0 = time.perf_counter()
            oom = False
            try:
                prob_map, scale = _predict_prob(model, bgr, Config.INFER_SIZE)
            except torch.cuda.OutOfMemoryError:
                oom = True
            if oom:
                gc.collect()
                common.clear_cuda_cache()
                prob_map, scale = _predict_prob(model, bgr, Config.INFER_SIZE_FALLBACK)
                notes.append(f'VRAM không đủ ở {Config.INFER_SIZE} px -> tự hạ xuống {Config.INFER_SIZE_FALLBACK} px.')
            cands = postprocess_dbnet(prob_map, scale, bgr.shape)
            t1 = time.perf_counter()

            crops = [
                common.warp_quad(bgr, c['quad'], pad=Config.DET_CROP_PAD,
                                 rotate_ratio=Config.ROTATE_RATIO, order_fn=common.order_quad_angle)
                for c in cands
            ]
            texts = common.vietocr_read_batch(crops, weights_path=vietocr_path)
            words = [{'polygon': c['polygon'].tolist(), 'text': t, 'score': c['score']}
                     for c, t in zip(cands, texts)]
            t2 = time.perf_counter()
        finally:
            common.clear_cuda_cache()

    return {'words': words, 'notes': notes,
            'timings': {'detect_ms': (t1 - t0) * 1000, 'recognize_ms': (t2 - t1) * 1000,
                        'total_ms': (t2 - t0) * 1000}}
