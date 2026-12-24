#!/usr/bin/env python
"""Step 2a: choose the enlargement interpolation (bicubic vs Lanczos) on our own images.

Only images coarser than 0.5 µm/px are enlarged (camera photos). Proxy test on 20 of them at native resolution:
shrink x0.5 (area), enlarge back x2 with each method, compare with the original:
  PSNR, SSIM (grey), and halo = mean overshoot beyond the original's local 3x3 min/max (ringing at edges).
Rule: higher mean SSIM wins unless its halo is > 1.5x the other's; ties -> bicubic.
Usage (env spatial):  python src/preprocessing/training_data/compare_interpolation.py      -> tables/interp_test.csv + printed decision
"""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest.config import Log, derived, load_config  # noqa: E402
from genest.io import load_rgb  # noqa: E402


def halo(out, orig):
    k = np.ones((3, 3), np.uint8)
    hi, lo = cv2.dilate(orig, k).astype(np.float32), cv2.erode(orig, k).astype(np.float32)
    return float((np.clip(out - hi, 0, None) + np.clip(lo - out, 0, None)).mean())


def main():
    cfg = load_config()
    log = Log(cfg, "compare_interpolation")
    rows = [r for r in csv.DictReader(open(derived(cfg, "tables", "manifest.csv"), newline=""))
            if float(r["native_um"]) > cfg["scale"]["target_um_per_px"] * (1 + cfg["scale"]["keep_tolerance"])]
    rng = np.random.default_rng(0)
    pick = [rows[i] for i in sorted(rng.choice(len(rows), size=min(20, len(rows)), replace=False))]
    raw = Path(cfg["paths"]["raw"])
    res = []
    for r in pick:
        img = load_rgb(raw / r["set"] / "Images" / r["file_name"])
        h, w = img.shape[:2]
        h, w = h - h % 2, w - w % 2
        img = img[:h, :w]
        small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        row = {"uid": r["uid"], "set": r["set"]}
        for name, interp in (("cubic", cv2.INTER_CUBIC), ("lanczos", cv2.INTER_LANCZOS4)):
            up_f = cv2.resize(small.astype(np.float32), (w, h), interpolation=interp)
            up = np.clip(np.rint(up_f), 0, 255).astype(np.uint8)
            g0, g1 = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY), cv2.cvtColor(up, cv2.COLOR_RGB2GRAY)
            row[f"{name}_psnr"] = round(peak_signal_noise_ratio(img, up, data_range=255), 3)
            row[f"{name}_ssim"] = round(structural_similarity(g0, g1, data_range=255), 4)
            row[f"{name}_halo"] = round(halo(up_f, img), 4)
        res.append(row)
        log(row)
    with open(derived(cfg, "tables", "interp_test.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(res[0]))
        w.writeheader()
        w.writerows(res)
    m = {k: float(np.mean([x[k] for x in res])) for k in res[0] if k not in ("uid", "set")}
    log("means:", {k: round(v, 4) for k, v in m.items()})
    better = "lanczos" if m["lanczos_ssim"] > m["cubic_ssim"] + 1e-4 else "cubic"
    other = "cubic" if better == "lanczos" else "lanczos"
    if m[f"{better}_halo"] > 1.5 * m[f"{other}_halo"]:
        better = other
    log(f"DECISION: enlarge with {better} (set scale.enlarge_interpolation in src/configs/config_v3.yaml)")


if __name__ == "__main__":
    main()
