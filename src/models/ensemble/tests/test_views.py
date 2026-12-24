#!/usr/bin/env python
"""Geometry of the 8 views, pixel by pixel (CPU, seconds). Run: cd Gene_ST; PYTHONPATH=src:src/models:src/models/ensemble <env spatial python> src/models/ensemble/tests/test_views.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/models/ensemble")]
import views as V                                                             # noqa: E402

rng = np.random.default_rng(0)
H, W = 137, 91
img = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
for v in V.VIEWS:
    t = V.transform(img, v)
    assert t.flags["C_CONTIGUOUS"] and t.shape[:2] == ((H, W) if v % 2 == 0 else (W, H)), v
    # whole-image check: a random object drawn on the view comes back where it was
    for _ in range(40):
        full = np.zeros((H, W), bool)
        y, x, h, w = rng.integers(0, H - 5), rng.integers(0, W - 5), rng.integers(3, 25), rng.integers(3, 25)
        full[y:y + h, x:x + w] = rng.random((min(h, H - y), min(w, W - x))) > 0.3
        full[y, x] = True
        tv = V.transform(full.astype(np.uint8), v).astype(bool)
        ys, xs = np.nonzero(tv)
        y0, x0 = ys.min(), xs.min()
        crop = tv[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        c, px, py = V.back(crop, int(x0), int(y0), v, H, W)
        got = np.zeros((H, W), bool)
        got[py:py + c.shape[0], px:px + c.shape[1]] = c
        assert np.array_equal(got, full), (v, y, x, h, w)
    # two different views are two different images, and the same view twice is the same
    assert np.array_equal(V.transform(img, v), V.transform(img, v))
    # the image transform is undone by the inverse applied to a whole-image crop
    c, px, py = V.back(t, 0, 0, v, H, W)
    assert px == 0 and py == 0 and np.array_equal(c, img), v
assert len({V.transform(img, v).tobytes() for v in V.VIEWS}) == 8, "the 8 views of a generic photo differ"
print("ok  views: geometry of 8 flips and rotations (320 objects)")
