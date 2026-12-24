#!/usr/bin/env python
"""Unit tests for genest.stain_aug (env bench_yolo26 or spatial; plain asserts).

Run: python src/genest/tests/test_stain_aug.py
* no step applied -> the image is returned unchanged; the stain round trip alone is exact (uint8)
* DAB -> H&E recolouring removes the DAB (brown) amount and keeps the image shape
* HED jitter keeps glass nearly white and changes stained tissue
* OD relative to the image's own white -> tinted (camera) glass keeps its colour under DAB swap + jitter
* greyscale / blur / JPEG keep the shape; timing on a 10 MP image (the largest P1 images)
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest.stain_aug import StainAugment  # noqa: E402

OFF = dict(p_hed=0, p_dab_swap=0, p_grey=0, p_blur=0, p_jpeg=0)


def ihc_like(h=200, w=300, seed=0):
    """Glass (240), blue haematoxylin nuclei and brown DAB nuclei, BGR uint8."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 240, np.uint8)
    for colour, n in (((170, 110, 90), 40), ((60, 90, 140), 40)):     # BGR: bluish (H), brown (DAB)
        for _ in range(n):
            y, x = int(rng.integers(5, h - 5)), int(rng.integers(5, w - 5))
            img[y - 4:y + 4, x - 4:x + 4] = colour
    return img


def test_identity_when_off():
    img = ihc_like()
    assert np.array_equal(StainAugment(**OFF)(img, ihc=True, rng=np.random.default_rng(0)), img)


def test_stain_round_trip_exact():
    sa = StainAugment(**OFF)
    img = np.random.default_rng(1).integers(0, 256, (64, 96, 3), dtype=np.uint8)
    assert np.abs(sa.from_hed(sa.to_hed(img)).astype(int) - img).max() <= 1
    for white in ([200.0, 230.0, 190.0], sa.white_of(img)):                     # any white reference inverts exactly
        assert np.abs(sa.from_hed(sa.to_hed(img, white), white).astype(int) - img).max() <= 1


def test_tinted_glass_keeps_its_colour():
    """Camera photo with greenish glass: DAB swap + jitter must leave the glass as it is and change the tissue."""
    img = ihc_like()
    glass = (img == 240).all(2)
    img[glass] = (190, 225, 200)                                             # BGR: dim greenish glass
    for white, tol in (("image", 6), ("fixed", None)):
        sa = StainAugment(**{**OFF, "p_dab_swap": 1.0, "p_hed": 1.0, "white": white})
        out = sa(img, ihc=True, rng=np.random.default_rng(5))
        dg = np.abs(out[glass].astype(int) - img[glass]).max()
        if tol is not None:
            assert dg <= tol, dg
            assert np.abs(out[~glass].astype(int) - img[~glass]).mean() > 3     # tissue still recoloured
        else:
            assert dg > 10, dg                                               # the old reference recolours the glass


def test_dab_swap_removes_brown():
    sa = StainAugment(**{**OFF, "p_dab_swap": 1.0})
    img = ihc_like()
    out = sa(img, ihc=True, rng=np.random.default_rng(2))
    d_in, d_out = sa.to_hed(img)[..., 2], sa.to_hed(out)[..., 2]
    brown = d_in > 0.3
    assert out.shape == img.shape and brown.sum() > 0
    assert np.abs(d_out[brown]).mean() < 0.05 * d_in[brown].mean(), (d_out[brown].mean(), d_in[brown].mean())
    assert np.array_equal(sa(img, ihc=False, rng=np.random.default_rng(2)), img)    # H&E images: no swap


def test_hed_jitter_keeps_glass_changes_tissue():
    sa = StainAugment(**{**OFF, "p_hed": 1.0, "hed_scale": 0.1, "hed_bias": 0.01})
    img = ihc_like()
    glass = (img == 240).all(2)
    for seed in range(5):
        out = sa(img, rng=np.random.default_rng(seed))
        assert np.abs(out[glass].astype(int) - 240).max() <= 6          # bias <= 0.01 OD -> a few grey levels
    outs = [sa(img, rng=np.random.default_rng(s)) for s in range(5)]
    assert any(np.abs(o[~glass].astype(int) - img[~glass]).mean() > 1 for o in outs)


def test_other_steps_keep_shape_and_time():
    sa = StainAugment(p_hed=1, p_dab_swap=1, p_grey=1, p_blur=1, p_jpeg=1)
    img = np.random.default_rng(3).integers(0, 256, (2620, 4122, 3), dtype=np.uint8)   # ~10.8 MP
    t0 = time.perf_counter()
    out = sa(img, ihc=True, rng=np.random.default_rng(4))
    dt = time.perf_counter() - t0
    assert out.shape == img.shape and out.dtype == np.uint8
    assert (out[..., 0] == out[..., 1]).all()                         # greyscale applied
    return f"PASS (all steps on a 10.8 MP image: {dt:.2f} s)"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            r = fn()
            print(f"{r.split()[0]} {name} {r[5:]}" if r else f"PASS {name}")
