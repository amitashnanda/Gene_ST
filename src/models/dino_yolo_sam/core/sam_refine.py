"""Stage 3: SAM refinement of YOLO masks, used the way SAM is meant to be used.

What the first version did (Gene_ST_v0/src/pipeline/6_sam_refinement_inference_test.py, 7_sam_refinement_test_set.py):
* converted the tile to RGB and handed the array to Ultralytics, which reads arrays as BGR -> SAM saw red and blue
  swapped (6:189-191, 7:328-329);
* ran on the tile STRETCHED to 1024x768, all boxes of a tile in one call, so each object got a few thousand pixels of
  SAM's 1024 px input and its mask came back at about 192x256 effective resolution;
* box prompt only; whatever SAM returned replaced the YOLO mask (no check).

Here:
* SAM sees the ORIGINAL image (true pixels, BGR as Ultralytics expects), never a normalized or resized copy;
* one crop per detection: the detection's box plus context, so the object fills SAM's input and the mask comes back at
  the image's own resolution;
* prompts from the YOLO mask: its box, a positive point deep inside it, negative points inside neighbouring detections;
* SAM's mask is cleaned (component that overlaps the YOLO mask, holes filled, as in the annotations) and ACCEPTED only
  if it agrees with the YOLO mask (IoU and area ratio, config `sam`); otherwise the YOLO mask is kept. SAM can sharpen
  a boundary; it can no longer replace a crypt by something else;
* evaluate.py --sam scores YOLO and YOLO + SAM on the same detections, and --sam-sweep scores several acceptance
  levels from ONE SAM pass, so the step (and its threshold) is used only if it measurably helps. SAM does not know the
  annotation convention (whole crypt including its epithelium); a first CPU check with SAM-B on 6 images lowered AP
  at IoU >= 0.6, which is why acceptance is strict by default and has to be confirmed with SAM-L on the full set.
"""
from pathlib import Path

import cv2
import numpy as np


def interior_point(mask):
    """(x, y) of the pixel deepest inside a boolean mask."""
    d = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(d.argmax()), d.shape)
    return int(x), int(y)


def fill_holes(mask):
    """Background regions that do not touch the border become foreground (annotations have no holes)."""
    bg = np.pad((~mask).astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(bg, None, (0, 0), 2)
    return mask | (bg[1:-1, 1:-1] == 1)


def main_component(mask, ref):
    """The connected component of `mask` that shares the most pixels with `ref` (all of `mask` if none does)."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    if n <= 2:
        return mask
    ov = np.bincount(lab[ref & mask], minlength=n)
    ov[0] = 0
    return lab == int(ov.argmax()) if ov.max() > 0 else mask


def tight(mask, x1, y1):
    cols = np.flatnonzero(mask.any(0))
    if cols.size == 0:
        return None
    rows = np.flatnonzero(mask.any(1))
    return mask[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], x1 + int(cols[0]), y1 + int(rows[0])


class SamRefiner:
    def __init__(self, cfg, device="cpu", weights=None):
        from ultralytics import SAM
        self.s = cfg["sam"]
        self.path = Path(cfg["paths"]["sam_weights"]) / (weights or self.s["weights"])
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.sam = SAM(str(self.path))
        self.device = device

    def window(self, x1, y1, w, h, W, H):
        """Crop window around a detection box: context on every side, at least min_crop, inside the image."""
        s = self.s
        gx, gy = s["context"] * w, s["context"] * h
        cx1, cy1, cx2, cy2 = x1 - gx, y1 - gy, x1 + w + gx, y1 + h + gy
        for _ in range(2):
            if cx2 - cx1 < s["min_crop"]:
                m = (s["min_crop"] - (cx2 - cx1)) / 2
                cx1, cx2 = cx1 - m, cx2 + m
            if cy2 - cy1 < s["min_crop"]:
                m = (s["min_crop"] - (cy2 - cy1)) / 2
                cy1, cy2 = cy1 - m, cy2 + m
        return max(0, int(np.floor(cx1))), max(0, int(np.floor(cy1))), min(W, int(np.ceil(cx2))), min(H, int(np.ceil(cy2)))

    def refine(self, bgr, dets, min_score=None):
        """bgr: the ORIGINAL image, uint8, B G R order (cv2.imread or load_rgb(...)[..., ::-1]).
        dets: [{'mask': bool crop, 'x1': int, 'y1': int, 'score': float, ...}], mask crops in original pixels.
        Detections scoring below min_score are not sent to SAM. The YOLO masks stay in place; every entry gets
        'sam' = {'iou', 'area_ratio'} (None if not tried) and 'sam_mask' = (mask, x1, y1) in original pixels (None if
        SAM gave nothing). apply() then chooses between the two masks."""
        s = self.s
        H, W = bgr.shape[:2]
        min_score = s.get("min_score", 0.0) if min_score is None else min_score
        pts = []
        for d in dets:
            px, py = interior_point(d["mask"])
            pts.append((d["x1"] + px, d["y1"] + py))
        for i, d in enumerate(dets):
            d["sam"], d["sam_mask"] = None, None
            if d["score"] < min_score:
                continue
            h, w = d["mask"].shape
            cx1, cy1, cx2, cy2 = self.window(d["x1"], d["y1"], w, h, W, H)
            crop = np.ascontiguousarray(bgr[cy1:cy2, cx1:cx2])
            ym = np.zeros(crop.shape[:2], bool)
            oy, ox = d["y1"] - cy1, d["x1"] - cx1
            ym[oy:oy + h, ox:ox + w] = d["mask"]
            f = min(1.0, s["max_crop"] / max(crop.shape[:2]))
            if f < 1.0:
                size = (max(1, round(crop.shape[1] * f)), max(1, round(crop.shape[0] * f)))
                crop_s = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
                ym_s = cv2.resize(ym.astype(np.float32), size, interpolation=cv2.INTER_LINEAR) > 0.5
            else:
                crop_s, ym_s = crop, ym
            if not ym_s.any():
                continue
            ys, xs = np.nonzero(ym_s)
            bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            mx, my = s["box_margin"] * bw, s["box_margin"] * bh
            box = [max(0, xs.min() - mx), max(0, ys.min() - my), min(ym_s.shape[1] - 1, xs.max() + mx),
                   min(ym_s.shape[0] - 1, ys.max() + my)]
            points, labels = [list(interior_point(ym_s))], [1]
            if s.get("negative_points", True):
                neg = []
                for j, (qx, qy) in enumerate(pts):
                    if j == i or not (cx1 <= qx < cx2 and cy1 <= qy < cy2):
                        continue
                    sx, sy = int((qx - cx1) * f), int((qy - cy1) * f)
                    sx, sy = min(sx, ym_s.shape[1] - 1), min(sy, ym_s.shape[0] - 1)
                    if not ym_s[sy, sx]:
                        neg.append((np.hypot(sx - points[0][0], sy - points[0][1]), [sx, sy]))
                for _, p in sorted(neg)[:8]:
                    points.append(p)
                    labels.append(0)
            r = self.sam.predict(crop_s, bboxes=[[float(v) for v in box]], points=[points], labels=[labels],
                                 device=self.device, verbose=False)[0]
            if r.masks is None or len(r.masks.data) == 0:
                d["sam"] = {"iou": 0.0, "area_ratio": 0.0}
                continue
            m = r.masks.data[0].cpu().numpy().astype(bool)
            if m.shape != ym_s.shape:
                m = cv2.resize(m.astype(np.float32), ym_s.shape[::-1], interpolation=cv2.INTER_LINEAR) > 0.5
            m = fill_holes(main_component(m, ym_s))
            union = (m | ym_s).sum()
            iou = float((m & ym_s).sum() / union) if union else 0.0
            ratio = float(m.sum() / ym_s.sum())
            d["sam"] = {"iou": round(iou, 4), "area_ratio": round(ratio, 4)}
            if f < 1.0:
                m = cv2.resize(m.astype(np.float32), (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.5
            d["sam_mask"] = tight(m, cx1, cy1)
        return dets

    def accepted(self, d, accept_iou=None, area_ratio=None):
        """SAM's mask replaces the YOLO mask only if the two agree: IoU and area ratio inside the limits."""
        if not d.get("sam") or d.get("sam_mask") is None:
            return False
        iou = self.s["accept_iou"] if accept_iou is None else accept_iou
        lo, hi = self.s["area_ratio"] if area_ratio is None else area_ratio
        return d["sam"]["iou"] >= iou and lo <= d["sam"]["area_ratio"] <= hi

    def apply(self, dets, accept_iou=None, area_ratio=None):
        """New list after refine(): SAM's mask where accepted, the YOLO mask otherwise ('sam'['used'] says which)."""
        out = []
        for d in dets:
            e = {k: v for k, v in d.items() if k != "sam_mask"}
            if d.get("sam") is not None:
                use = self.accepted(d, accept_iou, area_ratio)
                e["sam"] = {**d["sam"], "used": bool(use)}
                if use:
                    e["mask"], e["x1"], e["y1"] = d["sam_mask"]
            out.append(e)
        return out
