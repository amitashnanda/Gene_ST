"""Geometry of test-time augmentation (8 flips and rotations) and the run-any-model helpers used by predict_views.py.

View k: f = k // 4 (horizontal flip first), r = k % 4 (then rot90 counter-clockwise, r times).
A detection found on the transformed photo is mapped back to the photo's own frame: the mask crop is rotated and flipped back, and
its box is placed by the corner pixels of the crop (tested pixel by pixel against whole images in tests/test_views.py)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
VIEWS = tuple(range(8))


def transform(img, view):
    """H x W [x C] array -> the view's array (copy, contiguous)."""
    f, r = view // 4, view % 4
    out = np.fliplr(img) if f else img
    return np.ascontiguousarray(np.rot90(out, r))


def back(crop, x, y, view, H, W):
    """crop: h x w array found at (x, y) on the view of an H x W photo -> (crop, x, y) on the photo."""
    f, r = view // 4, view % 4
    h, w = crop.shape[:2]

    def j_of(i, j):                                        # pixel (i, j) of the view -> pixel of J = the flipped photo
        if r == 0:
            return i, j
        if r == 1:
            return j, W - 1 - i
        if r == 2:
            return H - 1 - i, W - 1 - j
        return H - 1 - j, i
    c = np.rot90(crop, -r)
    (i1, j1), (i2, j2) = j_of(y, x), j_of(y + h - 1, x + w - 1)
    y0, y1, x0, x1 = min(i1, i2), max(i1, i2), min(j1, j2), max(j1, j2)
    if f:
        c = np.fliplr(c)
        x0, x1 = W - 1 - x1, W - 1 - x0
    assert c.shape[:2] == (y1 - y0 + 1, x1 - x0 + 1), (c.shape, (y0, y1, x0, x1), view)
    return np.ascontiguousarray(c), int(x0), int(y0)


class Predictor:
    """One finished model of the ensemble, loaded once. predict(rgb) -> list of {category_id, score, mask (bool crop), x1, y1}."""

    def __init__(self, member, weights_kind, device, keep=0.001, max_det=300):
        import torch
        import yaml
        cfg = yaml.safe_load((ROOT / "src/models/ensemble/configs/members.yaml").read_text())
        m = cfg["members"][member]
        self.run, self.wname, self.device, self.keep, self.max_det = ROOT / m["run"], m["weights"][weights_kind], device, keep, max_det
        rc = yaml.safe_load((self.run / "run_config.yaml").read_text())
        s = rc["settings"]
        self.torch = torch
        if m["run"].startswith("runs/fm/"):
            import sys
            sys.path[:0] = [str(ROOT / "src/models/fm/core"), str(ROOT / "src/models/fm")]
            from common import hf_env, load_config
            from engine import build_model
            fm_cfg = load_config()
            hf_env(fm_cfg)
            self.model = build_model(fm_cfg, s).to(device).eval()
            ck = torch.load(self.run / "weights" / f"{self.wname}.pt", map_location="cpu", weights_only=False)
            self.model.load_trainable(ck["ema"] if self.wname == "last" else ck["model"])
        else:                                              # whole-photo families: mask2former, maskrcnn (genest/photo)
            import importlib
            spec = importlib.import_module({"mask2former": "mask2former.model", "maskrcnn": "maskrcnn.model"}[m["run"].split("/")[1]]).SPEC
            from genest.photo.evaluate import load_weights
            self.model = spec.build(spec.cfg, s).to(device).eval()
            load_weights(self.model, self.run, self.wname)

    def predict(self, rgb):
        torch = self.torch
        with torch.inference_mode():
            img = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).to(self.device)
            raw = self.model.predict_raw(img, min_score=self.keep, max_det=self.max_det)
        return [{"category_id": d["label"] + 1, "score": float(d["score"]), "mask": d["mask"], "x1": d["x1"], "y1": d["y1"]} for d in self.model.finish(raw, self.keep)]


def to_coco(dets, key, H, W, keyname):
    """Detections of one photo (own frame, crops) -> COCO results with full-frame RLE; boxes tight around the mask."""
    from genest.evaluation import rle_from_crop
    out = []
    for d in dets:
        m = np.asarray(d["mask"], bool)
        ys, xs = np.nonzero(m)
        if not len(ys):
            continue
        rle = rle_from_crop(m, d["x1"], d["y1"], H, W)
        if rle is None:
            continue
        out.append({keyname: key, "category_id": int(d["category_id"]), "score": float(d["score"]), "segmentation": rle,
                    "bbox": [int(d["x1"] + xs.min()), int(d["y1"] + ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]})
    return out


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.rename(path)
