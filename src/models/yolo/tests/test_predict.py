#!/usr/bin/env python
"""Unit tests for yolo.predict (env bench_yolo26; plain asserts, CPU).

Run: python src/models/yolo/tests/test_predict.py
* collect(): box-local masks land at the right place after P0's frame scaling and after P1's padding cut
* native_resize(): the same size as Ultralytics' loader
* an untrained yolo26n-seg end to end on CPU: every RLE has the requested frame size, boxes inside the frame
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils

SRC = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(SRC / "models"), str(SRC)]
os.environ.setdefault("YOLO_CONFIG_DIR", "/path/to/cache/ultralytics")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

from yolo.predict import collect, native_resize, predict_native, predict_whole  # noqa: E402


class _Masks:
    def __init__(self, crops):
        self._crops = crops

    def crops(self):
        return iter(self._crops)


class _Boxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = torch.tensor(xyxy, dtype=torch.float32), torch.tensor(cls), torch.tensor(conf)


class _Result:
    def __init__(self, crops, xyxy, cls, conf):
        self.masks, self.boxes = _Masks(crops), _Boxes(xyxy, cls, conf)

    def __len__(self):
        return len(self.boxes.xyxy)


def test_collect_native_scaling():
    m = torch.zeros(50, 60, dtype=torch.bool)
    m[5:45, 6:56] = True                                   # mask pixels x 56..106, y 25..65 in a 100 x 200 frame
    r = _Result([((50, 20, 110, 70), m)], [[56, 25, 106, 65]], [0], [0.9])
    out = collect(r, (400, 800), fx=4.0, fy=4.0)
    assert len(out) == 1 and out[0]["category_id"] == 1 and out[0]["segmentation"]["size"] == [400, 800]
    got = mask_utils.decode(out[0]["segmentation"])
    exp = np.zeros((400, 800), np.uint8)
    exp[100:260, 224:424] = 1
    assert np.array_equal(got, exp)
    assert out[0]["bbox"] == [224.0, 100.0, 200.0, 160.0]


def test_collect_cuts_padding():
    m = torch.ones(30, 30, dtype=torch.bool)
    r = _Result([((90, 50, 120, 80), m)], [[90, 50, 120, 80]], [1], [0.5])
    out = collect(r, (64, 100))                            # image 64 x 100 inside a 96 x 128 canvas
    got = mask_utils.decode(out[0]["segmentation"])
    assert out[0]["category_id"] == 2 and got.shape == (64, 100) and got.sum() == 14 * 10 and got[50:, 90:].all()
    assert out[0]["bbox"] == [90.0, 50.0, 10.0, 14.0]


def test_native_resize():
    img = np.zeros((1501, 3001, 3), np.uint8)
    assert native_resize(img, 1024).shape[:2] == (513, 1024)    # ceil(1501 * 1024 / 3001) = 513, as Ultralytics
    assert native_resize(np.zeros((700, 1024, 3), np.uint8), 1024).shape[:2] == (700, 1024)


def test_untrained_model_end_to_end():
    from ultralytics import YOLO
    model = YOLO("yolo26n-seg.yaml")
    img = np.random.default_rng(0).integers(0, 255, (150, 230, 3), dtype=np.uint8)
    for dets, (H, W) in ((predict_whole(model, img, conf=0.0, max_det=20, half=False, device="cpu"), (150, 230)),
                         (predict_native(model, img, (300, 460), imgsz=128, conf=0.0, max_det=20, half=False,
                                         device="cpu"), (300, 460))):
        for d in dets:
            x, y, w, h = d["bbox"]
            assert d["segmentation"]["size"] == [H, W] and 0 <= x <= x + w <= W and 0 <= y <= y + h <= H
            assert d["category_id"] in (1, 2) and 0 <= d["score"] <= 1


def test_p0_mapping_oracle_on_val():
    """Native-resolution ground truth, drawn in P0's 1024 frame as if predicted, mapped by collect() to the 0.5 µm/px
    frame and scored against raw_0.5um/coco/val.json: AP50 must be ~1 (any frame or axis error collapses it)."""
    from genest.config import derived, load_config
    from genest.evaluation import load_gt, score
    cfg = load_config()
    nat_p, half_p = derived(cfg, "native_yolo", "coco", "val.json"), derived(cfg, cfg["variants"]["raw"], "coco", "val.json")
    if not (nat_p.is_file() and half_p.is_file()):
        return "SKIP (dataset/derived not built)"
    gn, gh = load_gt(nat_p), load_gt(half_p)
    uid2h = {im["extra"]["uid"]: im["id"] for im in gh.dataset["images"]}
    dets, ids = [], []
    for im in sorted(gn.dataset["images"], key=lambda x: x["id"])[::6]:          # 41 of 245, all domains
        w0, h0 = im["width"], im["height"]
        h1, w1 = native_resize(np.zeros((h0, w0, 1), np.uint8), 1024).shape[:2]
        t = gh.imgs[uid2h[im["extra"]["uid"]]]
        crops, boxes, cls = [], [], []
        for a in gn.loadAnns(gn.getAnnIds(imgIds=[im["id"]])):
            poly = (np.asarray(a["segmentation"][0], float).reshape(-1, 2) * [w1 / w0, h1 / h0]).ravel().tolist()
            m = mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects([poly], h1, w1))).astype(bool)
            ys, xs = np.nonzero(m)
            if xs.size == 0:
                continue
            x1, y1, x2, y2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            crops.append(((int(x1), int(y1), int(x2), int(y2)), torch.from_numpy(m[y1:y2, x1:x2].copy())))
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
            cls.append(a["category_id"] - 1)
        for d in collect(_Result(crops, boxes, cls, [1.0] * len(cls)), (t["height"], t["width"]),
                         fx=t["width"] / w1, fy=t["height"] / h1):
            d["image_id"] = t["id"]
            dets.append(d)
        ids.append(t["id"])
    m = score(gh, dets, img_ids=ids, nb=10)
    res = {c: (round(v["mask"]["AP50"], 3), round(v["mask"]["AP"], 3))
           for c, v in m["domains"]["all"]["classes"].items()}
    assert all(ap50 > 0.97 for ap50, _ in res.values()), res
    return f"PASS ({len(ids)} images; mask AP50, AP50:95 after the 1024-frame round trip: {res})"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            r = fn()
            print(f"{r.split()[0] if r else 'PASS'} {name} {r[5:] if r else ''}".rstrip())
