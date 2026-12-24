"""Whole-image YOLO26-seg prediction -> instances in the 0.5 µm/px ground-truth frame (unified COCO-RLE results).

Two input modes, matching how each experiment was trained:
* whole (P1-P3): the 0.5 µm/px image itself, padded right/bottom with glass grey to a multiple of 32 and predicted
  at exactly that size (no resize); masks are cut back to the image.
* native (P0): the original image, long side resized to imgsz exactly as Ultralytics' loader does (bilinear, ceil),
  letterboxed by the Ultralytics predictor; boxes and masks are then mapped to the 0.5 µm/px frame (out_hw).
Masks stay box-local (Ultralytics `Masks.crops`), so large images never need N full-frame masks in memory.
half=True -> FP16 compute (Ultralytics 8.4: quantize=16). Each detection: {category_id (1 Crypt, 2 Gland), score,
segmentation (compressed RLE, out frame), bbox [x, y, w, h]}.
"""
import math

import cv2
import numpy as np
import torch

from genest.evaluation import rle_from_crop
from yolo.data import GLASS


def _tight(m, x1, y1):
    """Cut a boolean mask to its nonzero rows and columns -> (mask, x1, y1), or None if it is empty."""
    cols = np.flatnonzero(m.any(0))
    if cols.size == 0:
        return None
    rows = np.flatnonzero(m.any(1))
    return m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], x1 + int(cols[0]), y1 + int(rows[0])


def collect(r, out_hw, fx=1.0, fy=1.0):
    """Ultralytics Results (retina masks) -> detections in an out_hw frame = the result's frame scaled by (fx, fy)."""
    H, W = out_hw
    if r.masks is None or len(r) == 0:
        return []
    boxes = r.boxes.xyxy.float().cpu().numpy()
    cls = r.boxes.cls.int().cpu().numpy()
    conf = r.boxes.conf.float().cpu().numpy()
    out = []
    for i, ((x1, y1, _, _), m) in enumerate(r.masks.crops()):
        m = (m.float().cpu().numpy() if torch.is_tensor(m) else np.asarray(m, np.float32)) > 0.5
        t = _tight(m, int(x1), int(y1))
        if t is None:
            continue
        m, x1, y1 = t
        if fx != 1.0 or fy != 1.0:
            h, w = m.shape
            X1, Y1 = round(x1 * fx), round(y1 * fy)
            X2, Y2 = max(X1 + 1, round((x1 + w) * fx)), max(Y1 + 1, round((y1 + h) * fy))
            m = cv2.resize(m.astype(np.float32), (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_LINEAR) > 0.5
            x1, y1 = X1, Y1
        rle = rle_from_crop(m, x1, y1, H, W)
        if rle is None:
            continue
        b = np.clip(boxes[i] * np.array([fx, fy, fx, fy]), 0, [W, H, W, H])
        out.append({"category_id": int(cls[i]) + 1, "score": round(float(conf[i]), 5), "segmentation": rle,
                    "bbox": [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2] - b[0]), 2),
                             round(float(b[3] - b[1]), 2)]})
    return out


def _nms(iou):
    """iou=None keeps Ultralytics' prediction default for the duplicate removal (class-aware box NMS at IoU 0.5 in
    Ultralytics 8.4; its own validation uses 0.7)."""
    return {} if iou is None else {"iou": float(iou)}


def predict_whole(model, img, conf=0.001, max_det=300, half=True, device=None, grid=32, out_hw=None, iou=None):
    """P1-P3: img = 0.5 µm/px BGR image; returns detections in its own frame, or mapped to out_hw (e.g. the original
    patch the image was resampled from). grid: canvas sides are rounded up to a multiple of it, as in training
    (P1-P3: 256), which also keeps cuDNN's per-size setup rare."""
    h, w = img.shape[:2]
    H, W = math.ceil(h / grid) * grid, math.ceil(w / grid) * grid
    canvas = np.full((H, W, 3), GLASS, np.uint8)
    canvas[:h, :w] = img
    r = model.predict(canvas, imgsz=(H, W), conf=conf, max_det=max_det, retina_masks=True,
                      quantize=16 if half else None, device=device, verbose=False, **_nms(iou))[0]
    if out_hw is None:
        return collect(r, (h, w))
    return collect(r, out_hw, fx=out_hw[1] / w, fy=out_hw[0] / h)


def native_resize(img, imgsz):
    """Ultralytics BaseDataset.load_image (rect mode): long side -> imgsz, bilinear, sizes rounded up."""
    h0, w0 = img.shape[:2]
    r0 = imgsz / max(h0, w0)
    if r0 == 1:
        return img
    w1, h1 = min(math.ceil(w0 * r0), imgsz), min(math.ceil(h0 * r0), imgsz)
    return cv2.resize(img, (w1, h1), interpolation=cv2.INTER_LINEAR)


def predict_native(model, img, out_hw, imgsz=1024, conf=0.001, max_det=300, half=True, device=None, iou=None):
    """P0: img = original BGR image; returns detections in the out_hw (0.5 µm/px) frame."""
    img = native_resize(img, imgsz)
    h1, w1 = img.shape[:2]
    r = model.predict(img, imgsz=imgsz, conf=conf, max_det=max_det, retina_masks=True,
                      quantize=16 if half else None, device=device, verbose=False, **_nms(iou))[0]
    H2, W2 = out_hw
    return collect(r, out_hw, fx=W2 / w1, fy=H2 / h1)
