#!/usr/bin/env python
"""Unit tests for the preprocessing modules (plain asserts; no pytest needed).
Usage (env spatial):  python src/genest/tests/test_preprocessing.py
"""
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import color, scale, split  # noqa: E402


def test_lab_matches_histomicstk():
    try:
        from histomicstk.preprocessing.color_conversion import lab_to_rgb, rgb_to_lab
    except ImportError:                                                  # only the `spatial` env has HistomicsTK
        return "SKIP (histomicstk not installed in this env)"
    rgb = np.random.default_rng(0).integers(0, 256, (37, 41, 3)).astype(np.float64)
    assert np.allclose(color.rgb_to_lab(rgb), rgb_to_lab(rgb), atol=1e-9)
    lab = color.rgb_to_lab(rgb)
    assert np.allclose(color.lab_to_rgb(lab), lab_to_rgb(lab), atol=1e-6)
    assert np.allclose(color.lab_to_rgb(lab), rgb, atol=1e-6)          # round trip


def test_reinhard_identity_and_target():
    rng = np.random.default_rng(1)
    img = np.full((200, 200, 3), 240, np.uint8)
    img[40:160, 40:160] = rng.integers(60, 200, (120, 120, 3))         # "tissue" on glass
    lab, mu, sd, frac = color.lab_stats(img)
    assert 0.3 < frac < 0.45, frac
    same = color.reinhard_from_lab(lab, mu, sd, mu, sd)
    assert np.abs(same.astype(int) - img).max() <= 1                    # onto its own statistics: identity
    tgt_mu, tgt_sd = mu + [0.2, 0.05, -0.03], sd * 1.3
    out = color.reinhard_from_lab(lab, mu, sd, tgt_mu, tgt_sd)
    _, mu2, sd2, _ = color.lab_stats(out)
    assert np.allclose(mu2, tgt_mu, atol=0.05) and np.allclose(sd2, tgt_sd, rtol=0.15)


CC_TEST = {"white_ref_top_fraction": 0.02, "tissue_od_threshold": 0.15, "min_tissue_fraction": 0.05,
           "glass_region": {"lowres_factor": 8, "window": 5, "std_max": 3.0, "od_max": 0.25, "open_radius": 3,
                            "min_area_lowres": 156, "feather_sigma_px": 8}}


def test_reinhard_protected_keeps_glass_neutral():
    rng = np.random.default_rng(2)
    H = W = 480
    ramp = np.linspace(0.85, 1.0, W)[None, :, None]                      # vignetting: glass 15 % darker at the left
    img = np.clip(np.array([178, 230, 176]) * ramp + rng.normal(0, 1.0, (H, W, 3)), 0, 255)   # green-cast, dim glass
    lum, chroma = rng.normal(0, 20, (240, 240, 1)), rng.normal(0, 4, (240, 240, 3))
    img[120:360, 200:440] = np.array([150, 120, 125]) + lum + chroma     # IHC-like tissue: small colour spread, so
    img = np.clip(img, 0, 255).astype(np.uint8)                          # the H&E target stretches chroma 3-4x
    lab, mu, sd, frac, prep = color.region_stats(img, CC_TEST)
    assert 0.15 < prep["glass_fraction"] < 0.85 and np.ptp(prep["ref"]) > 40   # glass found; its colour is the ref
    tgt_mu, tgt_sd = np.array([8.56, -0.14, 0.05]), np.array([0.51, 0.11, 0.022])   # H&E-like target
    out, clipped = color.reinhard_protected(img, lab, mu, sd, tgt_mu, tgt_sd, prep, glass=240, od_lo=0.02, od_hi=0.15)
    glass = prep["wg"] > 0.999
    med = np.median(out[glass], 0)
    assert np.ptp(med) <= 2 and abs(med.mean() - 240) <= 8, med          # dim, tinted glass -> neutral ~240
    plain = color.reinhard_from_lab(lab, mu, sd, tgt_mu, tgt_sd)         # plain Reinhard tints the glass
    assert np.ptp(np.median(plain[glass], 0)) > 10
    w = (1 - prep["wg"]) * color.stain_weight(prep["od"])
    full = w >= 0.999
    assert full.sum() > 20000
    assert np.abs(out[full].astype(int) - plain[full].astype(int)).max() <= 1      # tissue = Reinhard
    assert 0.0 <= clipped < 0.5
    sw = color.stain_weight(np.array([0.0, 0.02, 0.085, 0.15, 0.5]))
    assert np.allclose(sw, [0, 0, 0.5, 1, 1], atol=1e-6) and np.all(np.diff(sw) >= 0)


def test_tissue_mask_tinted_background():
    img = np.zeros((100, 100, 3), np.uint8)
    img[:] = (178, 230, 176)                                             # green camera cast, no tissue
    img[30:70, 30:70] = (120, 90, 140)
    m = color.tissue_mask(img)
    assert m[30:70, 30:70].all() and not m[:20].any()


def test_polygon_scaling_round_trip_and_raster():
    w, h = 400, 300
    poly = np.array([[50.5, 40.0], [300.0, 60.25], [280.0, 250.0], [70.0, 220.5]])
    w2, h2, sx, sy, method = scale.plan_resize(w, h, 0.252, 0.5)
    assert method == "area" and (w2, h2) == (round(w * 0.504), round(h * 0.504))
    p2 = scale.scale_polygon(poly.ravel(), sx, sy, w2, h2)
    assert np.allclose(p2 / (sx, sy), poly)
    assert abs(scale.polygon_area(p2) - scale.polygon_area(poly) * sx * sy) < 1e-6
    # Raster check: polygon mask at native size resized like the image vs scaled polygon rasterized.
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    m2 = cv2.resize(m.astype(np.float32) / 255, (w2, h2), interpolation=cv2.INTER_AREA) > 0.5
    r = np.zeros((h2, w2), np.uint8)
    cv2.fillPoly(r, [np.round(p2 * 16).astype(np.int32)], 255, lineType=cv2.LINE_8, shift=4)
    iou = (m2 & (r > 0)).sum() / (m2 | (r > 0)).sum()
    assert iou > 0.97, iou
    assert scale.plan_resize(100, 100, 0.4942, 0.5)[4] == "keep"
    assert scale.plan_resize(100, 100, 0.6, 0.5)[4] == "enlarge"


def test_group_keys():
    split.SLIDE_GROUPS = Path(tempfile.mkdtemp()) / "slide_groups.json"
    split.SLIDE_GROUPS.write_text(json.dumps({"sahoo_A": ["1000001", "1000002"], "sahoo_B": ["1000003"]}))
    assert split.describe("NCI", "Patient3_Boiling-2min_50HD0001.JPG")[0] == "Patient3"
    assert split.describe("BLB", "1000003_x1_y2_w3_h4_0.25um.png")[0] == "sahoo_B"
    assert split.describe("RUQ", "1000001.svs (1, 11513, 22413, 968, 827).png")[:2] == ("sahoo_A", "sahoo")
    assert split.describe("RUQ", "1000002 (1, 7980, 21498, 1601, 796).png")[0] == "sahoo_A"
    assert split.describe("RUQ", "2019_09_19__19_49__0078 (1, 1, 2, 3, 4).png")[:2] == ("soni", "soni")
    assert split.describe("RUQ", "50HD0094.png")[1] == "icc50_hd"
    assert split.describe("RUQ", "50HD0113.png")[1] == "icc50_soni"
    assert split.describe("RUQ", "im12.png")[:2] == ("sahoo_B", "im12")
    assert split.describe("RUQ", "multi1.png")[:2] == ("ruq_other", "other")
    assert split.describe("UTP", "NORM CASO 7 - 2019-03-01 09.12.01.ndpi_ROI__mpp0.44_reg1.png")[0] == \
        "NORM CASO 7 - 2019-03-01 09.12.01"
    assert split.describe("GTX", "GTEX-1J8Q3-2525_x1_y2_w3_h4_ds1.png")[0] == "GTEX-1J8Q3"
    assert split.describe("DVS", "HE__A003-3.jpg") == ("A003", "HE", "HE")
    assert split.describe("DVS", "CTNND1_A014-2.jpg") == ("A014", "CTNND1", "IHC")


def test_balanced_search():
    keys = ["a", "b", "c", "d", "e"]
    counts = np.array([[10, 10, 20, 0], [10, 50, 5, 0], [10, 20, 40, 0], [10, 10, 90, 0], [10, 10, 45, 0]])
    sel, score, _ = split.choose_val_groups(keys, counts, target=0.2, w_img=0.5)
    # crypts total 100, glands 200: {c} gives 20 % / 20 % / 20 % exactly
    assert sel == ["c"] and score < 1e-9, (sel, score)
    sel2, _, _ = split.choose_val_groups(keys, counts, constraint=lambda b, s: b[:, 2] == 0)
    assert "c" not in sel2


def test_pooled_stats_exact():
    """Pooling (n, sum, sum of squares) over images equals the statistics of the concatenated pixels."""
    rng = np.random.default_rng(3)
    parts = [rng.normal([8.5, -0.1, 0.03], [0.4, 0.1, 0.02], (int(n), 3)) for n in (1000, 50, 30000)]
    sums = [(len(x), x.sum(0), (x * x).sum(0)) for x in parts]
    mu, sd = color.pooled_stats(sums)
    allx = np.concatenate(parts)
    assert np.allclose(mu, allx.mean(0), atol=1e-12) and np.allclose(sd, allx.std(0), atol=1e-9)
    n, s1, s2 = color.region_sums(allx.reshape(-1, 1, 3), np.ones((len(allx), 1), bool))
    assert n == len(allx) and np.allclose(s1, allx.sum(0))
    # pooling from per-image (n, mean, SD), as normalize_reinhard.py does
    sums2 = [(len(x), len(x) * x.mean(0), len(x) * (x.std(0) ** 2 + x.mean(0) ** 2)) for x in parts]
    mu2, sd2 = color.pooled_stats(sums2)
    assert np.allclose(mu2, mu, atol=1e-12) and np.allclose(sd2, sd, atol=1e-9)


def test_reinhard_tiled_equals_whole():
    """The strip-wise native transform equals reinhard_protected on the whole image."""
    rng = np.random.default_rng(4)
    h, w = 301, 257
    rgb = np.full((h, w, 3), 232, np.uint8)
    rgb[40:260, 30:220] = rng.integers(60, 200, (220, 190, 3))                 # "tissue"
    rgb = cv2.GaussianBlur(rgb, (5, 5), 1.5)
    cc = {"tissue_od_threshold": 0.15, "white_ref_top_fraction": 0.02, "min_tissue_fraction": 0.05,
          "glass_region": {"lowres_factor": 8, "window": 5, "std_max": 3.0, "od_max": 0.25, "open_radius": 1,
                           "min_area_lowres": 4, "feather_sigma_px": 8}}
    prep = color.prepare(rgb, cc)
    lab, mu_s, sd_s, _, _ = color.region_stats(rgb, cc, prep)
    targets = {"a": (np.array([8.5, -0.1, 0.04]), np.array([0.5, 0.11, 0.02])),
               "b": (np.array([8.85, 0.03, 0.011]), np.array([0.36, 0.09, 0.011]))}
    res = color.reinhard_protected_tiled(rgb, mu_s, sd_s, targets, prep["ref"], prep["wg"], rows=37)
    for k, (mu_t, sd_t) in targets.items():
        whole, clip = color.reinhard_protected(rgb, lab, mu_s, sd_s, mu_t, sd_t, prep)
        tiled, clip_t = res[k]
        d = np.abs(tiled.astype(int) - whole.astype(int))
        assert d.max() <= 1 and (d > 0).mean() < 1e-3, (k, d.max(), (d > 0).mean())
        assert abs(clip - clip_t) < 1e-9


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    skipped = 0
    for t in tests:
        r = t()
        skipped += bool(r)
        print(f"{r.split()[0] if r else 'PASS'} {t.__name__}{r[4:] if r else ''}")
    print(f"all {len(tests) - skipped} tests passed" + (f", {skipped} skipped" if skipped else ""))
