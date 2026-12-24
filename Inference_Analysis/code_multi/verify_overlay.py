#!/usr/bin/env python
"""Draws one saved crypt outline (<patch>_crypt_<id>_mask_coords.json, slide pixels) back onto its patch.

   IA_SAMPLE=<sample> /path/to/envs/sc_model/bin/python code_multi/verify_overlay.py --coords <..._mask_coords.json> [--patch <patch image>] [--output_dir verification_outputs]

The patch, its position on the slide and its size are read from the result's crypts_slide.json (two folders above extracted_regions/crypts); --patch only if another image is wanted.
Three panels: the patch, the outline, the filled outline."""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image as PILImage  # noqa: E402

from common import HERE, to_patch  # noqa: E402

PILImage.MAX_IMAGE_PIXELS = None


def verify_overlay(coords, patch=None, output_dir=None):
    coords = Path(coords).resolve()
    m = re.fullmatch(r"(.+)_crypt_(\d+)_(?:mask|sam)_coords\.json", coords.name)
    if not m:
        raise SystemExit(f"not a coordinates file: {coords.name}")
    J = json.loads((coords.parents[2] / "crypts_slide.json").read_text())
    p = next(x for x in J["patches"] if Path(x["patch_name"]).stem == m.group(1))
    info = p["patch_info"]
    polys = json.loads(coords.read_text())
    img = np.array(PILImage.open(patch or p["patch_image"]).convert("RGB"))
    H, W = img.shape[:2]
    if (W, H) != (info["output_width"], info["output_height"]):
        print(f"WARNING: image {W} x {H}, expected {info['output_width']} x {info['output_height']}: overlay may be misaligned")
    q = [np.array(to_patch(x, info)) for x in polys if len(x) >= 3]
    a = np.vstack(q)
    print(f"{J['title']}, {J['weights']}, {J['patch_set']}: {p['patch_name']} crypt {m.group(2)}; {len(polys)} outline(s), {sum(len(x) for x in polys)} points")
    print(f"  patch on the slide: ({info['wsi_xmin']}, {info['wsi_ymin']}), {info['original_width']} x {info['original_height']} slide px; image {W} x {H}")
    print(f"  outline in the image: x {a[:, 0].min():.1f} to {a[:, 0].max():.1f}, y {a[:, 1].min():.1f} to {a[:, 1].max():.1f}", "" if a.min() >= -1 and a[:, 0].max() <= W and a[:, 1].max() <= H else "  WARNING: outside the image")
    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig.suptitle(f"{J['title']}, {J['weights']}, {J['patch_set']}: {p['patch_name']} crypt {m.group(2)}", fontsize=16, fontweight="bold")
    for ax, t in zip(axes, ("Original Patch", f"Outline Overlay\n({len(polys)} polygon(s))", "Filled Overlay (alpha=0.4)")):
        ax.imshow(img)
        ax.set_title(t, fontsize=14, fontweight="bold")
        ax.axis("off")
    for x in q:
        axes[1].add_patch(mpatches.Polygon(x, fill=False, edgecolor="yellow", linewidth=2.5))
        axes[2].add_patch(mpatches.Polygon(x, fill=True, alpha=0.4, facecolor="red", edgecolor="yellow", linewidth=2))
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    out = Path(output_dir or HERE / "verification_outputs")
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"verify_{J['category']}_{J['model']}_{J['weights']}_{J['patch_set']}_{m.group(1)}_crypt_{m.group(2)}.png"
    plt.savefig(f, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  saved:", f)
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coords", required=True)
    ap.add_argument("--patch", default=None)
    ap.add_argument("--output_dir", default=None)
    a = ap.parse_args()
    verify_overlay(a.coords, a.patch, a.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
