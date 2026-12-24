#!/usr/bin/env python
"""Reinhard-normalize inference patches (e.g. Visium) exactly as the native training copies of P01 / P02.

  python src/preprocessing/visium/normalize_patches.py --input dataset/inference_dataset/small_intestine/old_patches/old_patches_A1 \\
      --um-per-px 0.1721 [--workers 8]                                     (env spatial, as normalize_reinhard.py)

- Source statistics: the stained tissue pixels (color.prepare + color.stats_mask: summed OD > 0.15 relative to the
  glass colour, outside the glass region) of every patch resampled to 0.5 µm/px (as resample_images: INTER_AREA to
  shrink), POOLED over all patches of the input folder. One folder = one Visium slide = one scanned slide, as the
  training statistics are pooled per scanned slide. Nothing from Visium enters any training statistic.
- Targets: references/targets.json of the derived root, never re-fitted: 'ihc' = tissue statistics of
  color_reference.png (P01, P2), 'he' = averaged training H&E target (P02, P3).
- Transform: color.reinhard_protected_tiled on the patch at its own resolution, glass weight map from the 0.5 µm/px
  preparation resized, glass white-balanced to color.glass_target (normalize_reinhard.py apply_work, native branch).
- QA: the output, resampled to 0.5 µm/px, measured on the same tissue pixels, pooled -> compared with the target.

Writes <paths.derived>/inference/reinhard_{ihc,he}/<input path below dataset/inference_dataset>/:
  <patch>.png (same names, PNG), patch_coords.txt (copied), stats.json, README.md. The input folder is read only.
"""
import argparse
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import color, scale  # noqa: E402
from genest.config import load_config  # noqa: E402
from genest.io import load_rgb, save_png  # noqa: E402

CFG = load_config()
CC, SC = CFG["color"], CFG["scale"]
ROOT = Path(__file__).resolve().parents[3]
DERIVED = ROOT / CFG["paths"]["derived"] if not Path(CFG["paths"]["derived"]).is_absolute() else Path(CFG["paths"]["derived"])
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
UM = None


def at_half_um(rgb):
    h, w = rgb.shape[:2]
    w2, h2, _, _, method = scale.plan_resize(w, h, UM, SC["target_um_per_px"], SC["keep_tolerance"])
    return scale.resample(rgb, w2, h2, method, enlarge=SC["enlarge_interpolation"])


def stats_work(path):
    rgb = at_half_um(load_rgb(path))
    prep = color.prepare(rgb, CC)
    m, frac = color.stats_mask(prep, CC)
    return path.name, color.region_sums(color.rgb_to_lab(rgb), m), float(frac), prep["glass_fraction"]


def apply_work(job):
    path, mu, sd, targets, outs = job
    nat = load_rgb(path)
    h, w = nat.shape[:2]
    rgb = at_half_um(nat)
    prep = color.prepare(rgb, CC)
    m, _ = color.stats_mask(prep, CC)
    lo, hi = CC["rolloff_od"]
    wg = cv2.resize(prep["wg"].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    res = color.reinhard_protected_tiled(nat, mu, sd, targets, prep["ref"], wg, glass=CC["glass_target"],
                                         od_lo=lo, od_hi=hi)
    clips, qa = {}, {}
    for v, (out, c) in res.items():
        save_png(outs[v] / (path.stem + ".png"), out)
        clips[v] = float(c)
        o = at_half_um(out)                                   # QA: same tissue pixels, measured after the transform
        qa[v] = color.region_sums(color.rgb_to_lab(o), m)
    return path.name, clips, qa


def main():
    global UM
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder of patches of ONE slide (read only)")
    ap.add_argument("--um-per-px", type=float, required=True, help="µm per pixel of the patches (Visium full-res 0.1721)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    UM = a.um_per_px
    src = Path(a.input).resolve()
    patches = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    if not patches:
        raise SystemExit(f"no images in {src}")
    base = (ROOT / "dataset" / "inference_dataset").resolve()
    rel = src.relative_to(base) if base in src.parents else Path(src.name)
    t = json.loads((DERIVED / "references" / "targets.json").read_text())
    targets = {v: (np.array(t[v]["mu"]), np.array(t[v]["sd"])) for v in ("ihc", "he")}
    outs = {v: DERIVED / "inference" / f"reinhard_{v}" / rel for v in targets}
    for o in outs.values():
        o.mkdir(parents=True, exist_ok=True)

    with Pool(min(a.workers, len(patches)), initializer=_init, initargs=(UM,)) as pool:
        st = pool.map(stats_work, patches)
        mu, sd = color.pooled_stats([s for _, s, _, _ in st])
        print(f"{len(patches)} patches, source statistics pooled over {sum(s[0] for _, s, _, _ in st):,} tissue pixels "
              f"at 0.5 µm/px: mu {np.round(mu, 4).tolist()} sd {np.round(sd, 4).tolist()}", flush=True)
        done = pool.map(apply_work, [(p, mu, sd, targets, outs) for p in patches])

    per = {name: {"tissue_fraction": frac, "glass_fraction": g, "tissue_px_0.5um": int(s[0])} for name, s, frac, g in st}
    report = {"input": str(src), "um_per_px": UM, "pooling": "all patches of the input folder (one slide)",
              "source_mu": mu.tolist(), "source_sd": sd.tolist(), "variants": {}}
    for v in targets:
        omu, osd = color.pooled_stats([q[v] for _, _, q in done])
        for name, c, _ in done:
            per[name][f"clip_fraction_{v}"] = c[v]
        report["variants"][v] = {"target_mu": targets[v][0].tolist(), "target_sd": targets[v][1].tolist(),
                                 "output_mu": omu.tolist(), "output_sd": osd.tolist(),
                                 "max_abs_diff_mu": float(np.abs(omu - targets[v][0]).max()),
                                 "max_abs_diff_sd": float(np.abs(osd - targets[v][1]).max()), "folder": str(outs[v])}
        print(f"{v}: target mu {np.round(targets[v][0], 4).tolist()} sd {np.round(targets[v][1], 4).tolist()} | "
              f"output mu {np.round(omu, 4).tolist()} sd {np.round(osd, 4).tolist()} | "
              f"clipping max {max(per[n][f'clip_fraction_{v}'] for n in per):.4f} -> {outs[v]}", flush=True)
    report["patches"] = per
    for v, o in outs.items():
        if (src / "patch_coords.txt").is_file():
            shutil.copy2(src / "patch_coords.txt", o / "patch_coords.txt")
        (o / "stats.json").write_text(json.dumps(report, indent=1))
        (o / "README.md").write_text(
            f"# Reinhard ({v}) copy of {rel}\n\nPatches of `{src}` normalized as the native training copies of "
            f"{'P01 / P2' if v == 'ihc' else 'P02 / P3'} (src/preprocessing/visium/normalize_patches.py): source statistics "
            f"pooled over the tissue of all {len(patches)} patches at 0.5 µm/px, target `references/targets.json` "
            f"['{v}'], glass white-balanced to {CC['glass_target']}. Same file stems, PNG; patch_coords.txt copied. "
            f"Statistics and QA: stats.json.\n")


def _init(um):
    global UM
    UM = um


if __name__ == "__main__":
    main()
