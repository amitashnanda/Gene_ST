#!/usr/bin/env python
"""Prepare a folder of inference patches (e.g. Visium) exactly as the training images were prepared.

  /path/to/envs/spatial/bin/python src/models/dino_yolo_sam/prepare_patches.py
        --input dataset/inference_dataset/small_intestine/old_patches/old_patches_A1 [--workers 8]            (CPU, seconds)

Per patch: Reinhard to the IHC reference on the patch's own whole-image statistics (reinhard_old.py) -> one scale factor (long side -> canvas side) -> centred on the square canvas,
padded with the patch's own glass colour -> lossless PNG. The input folder is only read.

Writes <derived>/inference/<input path below dataset/inference_dataset>/ : images/<patch stem>.png, canvas.csv
(geometry and padding colour per patch), patch_coords.txt (copy), README.md. Then: infer_patches.py --input <same folder>.
"""
import argparse
import shutil
from multiprocessing import Pool
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, canvas, reinhard_old, sam_refine
import canvas as C  # noqa: E402
import reinhard_old as R
from common import derived, load_config, write_csv
from genest.io import load_rgb

CFG = load_config()
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
G = {}


def prepared_dir(src):
    src = Path(src).resolve()
    base = (Path(CFG["paths"]["root"]) / "dataset" / "inference_dataset").resolve()
    return derived(CFG, "inference", src.relative_to(base) if base in src.parents else Path(src.name))


def init(mu, sd, fallback, out):
    cv2.setNumThreads(1)
    G.update(mu=mu, sd=sd, fallback=fallback, out=out)


def work(path):
    cv = CFG["canvas"]
    bgr = np.ascontiguousarray(load_rgb(path)[..., ::-1])
    h, w = bgr.shape[:2]
    norm = R.normalize(bgr, G["mu"], G["sd"], CFG["color"]["channel_order"])
    p = C.plan(w, h, cv["size"], cv["upscale"], cv["center"])
    small = C.resize(norm, p, cv["shrink_interp"], cv["enlarge_interp"])
    color, fb = C.pad_color(small, G["fallback"], cv["pad"]["top_fraction"], cv["pad"]["min_channel"])
    dst = G["out"] / "images" / (path.stem + ".png")
    if not cv2.imwrite(str(dst), C.to_canvas(small, p, color), [cv2.IMWRITE_PNG_COMPRESSION, int(cv["png_compression"])]):
        raise IOError(dst)
    return {"patch": path.name, "canvas": dst.name, "width": w, "height": h, "scale": f"{p['scale']:.6f}",
            "new_w": p["new_w"], "new_h": p["new_h"], "left": p["left"], "top": p["top"],
            "pad_r": int(color[2]), "pad_g": int(color[1]), "pad_b": int(color[0]), "pad_fallback": int(fb)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="folder of patches (read only)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    src = Path(a.input).resolve()
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no images in {src}")
    out = prepared_dir(src)
    (out / "images").mkdir(parents=True, exist_ok=True)
    order = CFG["color"]["channel_order"]
    mu, sd = R.reference_stats(CFG["paths"]["reference"], order)
    fallback = C.glass_color(cv2.imread(CFG["paths"]["reference"]), CFG["canvas"]["pad"]["top_fraction"])
    with Pool(min(a.workers, len(files)), initializer=init, initargs=(mu, sd, fallback, out)) as pool:
        rows = sorted(pool.map(work, files), key=lambda r: r["patch"])
    write_csv(out / "canvas.csv", rows)
    if (src / "patch_coords.txt").is_file():
        shutil.copy2(src / "patch_coords.txt", out / "patch_coords.txt")
    (out / "README.md").write_text(
        f"# dino_yolo_sam canvases of {src}\n\n{len(rows)} patches prepared by `src/models/dino_yolo_sam/prepare_patches.py` as "
        "the training images: old Reinhard to the IHC reference (HistomicsTK, whole-patch statistics), long side -> "
        f"{CFG['canvas']['size']} px, glass padding. `canvas.csv` holds the geometry that maps predictions back to the "
        "patch pixels.\n")
    print(f"{len(rows)} patches -> {out}")
    for r in rows:
        print(f"  {r['patch']}: {r['width']}x{r['height']} -> {r['new_w']}x{r['new_h']} at ({r['left']}, {r['top']}), "
              f"padding (R, G, B) ({r['pad_r']}, {r['pad_g']}, {r['pad_b']})")


if __name__ == "__main__":
    main()
