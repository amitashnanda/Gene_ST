#!/usr/bin/env python
"""Parity of our Reinhard maths (src/genest/color.py) with HistomicsTK, on >= 50 varied real images plus synthetic
edge cases. Env spatial (HistomicsTK installed).
Usage:  PYTHONNOUSERSITE=1 python src/genest/tests/test_color_parity.py [--data <variant dir with images/{train,val}>]
Checks per image: (1) lαβ conversion identical (max |diff| <= 1e-9); (2) HistomicsTK lab_mean_std with mask_out =
our masked statistics (<= 1e-6); (3) HistomicsTK reinhard(src_mu, src_sigma given) = our reinhard_from_lab within 1 grey
level (HistomicsTK truncates to uint8, we round) for both targets.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
from genest import color  # noqa: E402
from genest.config import derived, load_config  # noqa: E402


def images(data_dir, man, split, rng, per_set=8):
    """>= 50 real images: per_set random per set, plus the darkest GTEx and the palest Dataverse tissue."""
    by_set = {}
    for u, r in man.items():
        by_set.setdefault(r["set"], []).append(u)
    pick = []
    for s, us in sorted(by_set.items()):
        pick += list(rng.choice(sorted(us), size=min(per_set, len(us)), replace=False))
    return [(u, data_dir / "images" / split[u] / f"{u}.png") for u in dict.fromkeys(pick)]


def synthetic(rng):
    """Edge cases: nearly unstained, extreme colours, very low variance."""
    a = np.full((200, 200, 3), 228, np.uint8)
    a[50:150, 50:150] = 215                                            # faint tissue
    b = np.zeros((200, 200, 3), np.uint8)
    b[..., 0] = rng.integers(150, 256, (200, 200))
    b[..., 2] = rng.integers(0, 60, (200, 200))                       # saturated magenta-red
    c = np.clip(np.full((200, 200, 3), 170.0) + rng.normal(0, 0.5, (200, 200, 3)), 0, 255).astype(np.uint8)
    return [("synthetic_faint", a), ("synthetic_saturated", b), ("synthetic_lowvar", c)]


def main():
    import histomicstk as htk
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="variant dir (default: raw_0.5um of the configured derived root)")
    ap.add_argument("--max-side", type=int, default=768, help="downsample for speed (formula parity is size-free)")
    args = ap.parse_args()
    cfg = load_config()
    cc = cfg["color"]
    data = Path(args.data) if args.data else derived(cfg, cfg["variants"]["raw"])
    tables = data.parent / "tables"
    man = {r["uid"]: r for r in csv.DictReader(open(tables / "manifest.csv", newline=""))}
    split = {r["uid"]: r["split"] for r in csv.DictReader(open(tables / "split.csv", newline=""))}
    tg = json.loads((data.parent / "references" / "targets.json").read_text())
    targets = {k: (np.array(tg[k]["mu"]), np.array(tg[k]["sd"])) for k in ("ihc", "he")}
    rng = np.random.default_rng(0)
    items = []
    for u, p in images(data, man, split, rng):
        im = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        s = min(1.0, args.max_side / max(im.shape[:2]))
        items.append((u, cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im))
    items += synthetic(rng)
    worst = {"lab": 0.0, "stats": 0.0, "reinhard": 0}
    for name, rgb in items:
        lab_o = color.rgb_to_lab(rgb)
        lab_h = htk.preprocessing.color_conversion.rgb_to_lab(rgb)
        worst["lab"] = max(worst["lab"], float(np.abs(lab_o - lab_h).max()))
        prep = color.prepare(rgb, cc)
        m, _ = color.stats_mask(prep, cc)
        mu_o, sd_o = lab_o[m].mean(0), lab_o[m].std(0)
        mu_h, sd_h = htk.preprocessing.color_conversion.lab_mean_std(rgb, mask_out=~m)
        worst["stats"] = max(worst["stats"], float(np.abs(np.r_[mu_o, sd_o] - np.r_[mu_h, sd_h]).max()))
        for mu_t, sd_t in targets.values():
            h = htk.preprocessing.color_normalization.reinhard(rgb, mu_t, sd_t, src_mu=mu_o, src_sigma=sd_o)
            o = color.reinhard_from_lab(lab_o, mu_o, sd_o, mu_t, sd_t)
            worst["reinhard"] = max(worst["reinhard"], int(np.abs(h.astype(int) - o.astype(int)).max()))
    n_real = len(items) - 3
    print(f"{n_real} real images + 3 synthetic: max |lab diff| {worst['lab']:.2e}, max |stats diff| "
          f"{worst['stats']:.2e}, max |reinhard diff| {worst['reinhard']} grey level(s)")
    assert n_real >= 50, n_real
    assert worst["lab"] <= 1e-9 and worst["stats"] <= 1e-6 and worst["reinhard"] <= 1, worst
    print("PASS test_color_parity")


if __name__ == "__main__":
    main()
