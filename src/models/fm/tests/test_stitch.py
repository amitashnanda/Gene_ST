#!/usr/bin/env python
"""Tests of the token stitcher (src/models/fm/core/stitch.py) with small stand-in encoders: geometry is checked exactly.

  /path/to/envs/spatial/bin/python src/models/fm/tests/test_stitch.py          (CPU, seconds)
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
from stitch import Stitcher, n_tiles, reflect_pad, window  # noqa: E402

P = 14


class MeanEncoder(torch.nn.Module):
    """Token = mean RGB of its patch (3 channels): depends on the pixels only, not on the position in the tile."""
    patch = P

    def forward(self, x):
        return [F.avg_pool2d(x, P)]


class BiasedEncoder(MeanEncoder):
    """As MeanEncoder plus a fixed bias per in-tile position: what a ViT's position embedding does to its tokens."""

    def __init__(self, t):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.bias = torch.randn(3, t, t, generator=g)

    def forward(self, x):
        return [F.avg_pool2d(x, P) + self.bias[None].to(x)]


def expected(img):
    """Tokens of the whole image computed directly: pad bottom / right to a multiple of P by reflection, pool."""
    h, w = img.shape[-2:]
    x = reflect_pad(img[None], 0, (-w) % P, 0, (-h) % P)
    return F.avg_pool2d(x, P)[0]


def run(name, fn, results):
    try:
        fn()
        results.append((name, True, ""))
    except Exception as e:  # noqa: BLE001 - a test harness reports every failure
        results.append((name, False, f"{type(e).__name__}: {e}"))


def t_tiles_cover():
    for n in (1, 5, 31, 32, 33, 100):
        for t, s in ((32, 32), (32, 16), (16, 16), (16, 8)):
            for ph in (0, 1, s - 1):
                k = n_tiles(n, t, s, ph)
                assert -ph + (k - 1) * s + t >= n, (n, t, s, ph, k)                   # the last tile reaches the end
                assert k == 1 or -ph + (k - 2) * s + t < n, (n, t, s, ph, k)          # and no tile is superfluous


def t_matches_direct():
    """Position-independent encoder: stitched tokens = direct tokens, for any size, phase and overlap."""
    g = torch.Generator().manual_seed(0)
    st = Stitcher(MeanEncoder(), tile=16 * P, tile_batch=7, amp=False)
    for h, w in ((16 * P, 16 * P), (300, 517), (901, 420), (100, 90), (1000, 1403)):
        img = torch.rand(3, h, w, generator=g)
        want = expected(img)
        for overlap in (0.0, 0.5):
            for phase in (None, (3, 11), "random", "random"):
                got = st.tokens(img, overlap=overlap, phase=phase, generator=g)[0]
                assert got.shape == (3, math.ceil(h / P), math.ceil(w / P)), (got.shape, h, w)
                assert torch.allclose(got, want, atol=1e-5), (h, w, overlap, phase, float((got - want).abs().max()))


def t_bias_is_periodic_and_removed():
    """Position-dependent encoder: the stitched map carries the tile bias; the template removes it exactly."""
    t = 8
    enc = BiasedEncoder(t)
    st = Stitcher(enc, tile=t * P, amp=False)
    img = torch.rand(3, 40 * P, 33 * P, generator=torch.Generator().manual_seed(2))
    want = expected(img)
    raw = st.tokens(img, overlap=0.0, phase=(5, 2))[0]
    assert float((raw - want).abs().max()) > 0.5                                     # the bias is there
    tmpl = [enc.bias]
    for overlap, phase in ((0.0, (5, 2)), (0.5, (1, 3)), (0.0, "random")):
        got = st.tokens(img, overlap=overlap, phase=phase, template=tmpl, generator=torch.Generator().manual_seed(3))[0]
        assert torch.allclose(got, want, atol=1e-5), (overlap, phase, float((got - want).abs().max()))


def t_template_is_estimated():
    """position_template() recovers the bias (up to its mean over positions) from images alone."""
    t = 8
    enc = BiasedEncoder(t)
    st = Stitcher(enc, tile=t * P, amp=False)
    g = torch.Generator().manual_seed(4)
    imgs = [torch.rand(3, 60 * P, 60 * P, generator=g) for _ in range(6)]
    tmpl, n = st.position_template(imgs, n_phases=4, generator=g)
    want = enc.bias - enc.bias.mean(dim=(1, 2), keepdim=True)
    assert n > 500 and float((tmpl[0] - want).abs().max()) < 0.02, (n, float((tmpl[0] - want).abs().max()))
    img = torch.rand(3, 30 * P, 44 * P, generator=g)
    got = st.tokens(img, overlap=0.0, phase="random", template=tmpl, generator=g)[0]
    off = got - expected(img)                                                         # only the constant mean bias is left
    assert float((off - off.mean(dim=(1, 2), keepdim=True)).abs().max()) < 0.03


def t_window_and_padding():
    assert torch.equal(window(8, 0.0), torch.ones(8, 8))
    w = window(8, 0.5)
    assert float(w.min()) > 0 and float(w[3:5, 3:5].min()) == 1.0
    x = torch.arange(12.0).reshape(1, 1, 3, 4)
    y = reflect_pad(x, 9, 7, 5, 6)                                                    # pads larger than the image
    assert y.shape == (1, 1, 14, 20) and torch.equal(y[:, :, 5:8, 9:13], x)
    assert set(y.unique().tolist()) <= set(x.unique().tolist())


def t_small_image_one_tile():
    """An image smaller than a tile: one tile, reflected content dropped."""
    st = Stitcher(MeanEncoder(), tile=32 * P, amp=False)
    img = torch.rand(3, 200, 311, generator=torch.Generator().manual_seed(5))
    g = st.grid(200, 311)
    got = st.tokens(img)[0]
    assert (g["ny"], g["nx"]) == (1, 1) and torch.allclose(got, expected(img), atol=1e-5)


def t_direct_mode():
    """tile=None: the whole image in one encoder pass; no template, same token grid as the tiled modes."""
    st = Stitcher(MeanEncoder(), tile=None, amp=False)
    for h, w in ((200, 311), (901, 420)):
        img = torch.rand(3, h, w, generator=torch.Generator().manual_seed(6))
        got = st.tokens(img)[0]
        assert got.shape == (3, math.ceil(h / P), math.ceil(w / P)) and torch.allclose(got, expected(img), atol=1e-5)
    assert st.position_template([torch.rand(3, 300, 300)]) == (None, 0)


def main():
    results = []
    for name, fn in (("tiles cover the image, none superfluous", t_tiles_cover),
                     ("stitched = direct for a position-independent encoder (sizes, phases, overlap)", t_matches_direct),
                     ("position bias appears with the tile period and the template removes it", t_bias_is_periodic_and_removed),
                     ("position template estimated from images", t_template_is_estimated),
                     ("blending window and reflection padding", t_window_and_padding),
                     ("image smaller than one tile", t_small_image_one_tile),
                     ("direct mode (whole image, no tiles)", t_direct_mode)):
        run(name, fn, results)
    for name, ok, why in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {why}")
    n_ok = sum(ok for _, ok, _ in results)
    print(f"{n_ok}/{len(results)} tests passed")
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
