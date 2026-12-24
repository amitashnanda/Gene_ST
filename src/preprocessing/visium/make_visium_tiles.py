#!/usr/bin/env python
"""Visium H&E whole-slide images -> overlapping tiles of the MUCOSA at 0.5 µm/px for the crypt / gland inference.
CPU only.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/preprocessing/visium/make_visium_tiles.py --tissue small_intestine --slides A1 B1 C1 D1 --um-src 0.1725 --dry-run [--preview <folder>]
  $PY src/preprocessing/visium/make_visium_tiles.py --tissue small_intestine --slides A1 B1 C1 D1 --um-src 0.1725

Reads `dataset/inference_dataset/<tissue>/<slide>.jpg` (read only). Writes only below
`dataset/derived/v3/inference/tiles_<px>px_ov<percent>/`:
  <tissue>/<slide>/           the tiles (PNG) and one `<stem>_coordinates.json` per tile, in the format of the patch tool
                              (GeneST patch export v3). NOTHING ELSE: src/models/fm/infer_patches.py reads every image of its
                              --input folder as a patch. Pixel size and slide position come from the JSON files.
  _info/<tissue>/<slide>/     overview.jpg (tiles and mucosa outline on the slide), mucosa_mask.png (1/8 scale, 255 = mucosa),
                              tiles.csv (position, mucosa and tissue share of every tile), tiling.json (settings, numbers)
A slide folder that exists already is refused unless --redo.

Which part of a slide is tiled: the MUCOSA (villi, crypt zone, lymphoid tissue). Crypts and glands are only there; muscle,
submucosa and serosa, whose lobes, clefts and vessels can look like a U or an O, stay out of the mask. Rule: local density of
the hematoxylin signal (blurred over 30 µm) above a threshold per slide (Otsu between the two modes of the tissue), gaps of
up to 60 µm closed (between villi), holes filled, parts below 0.08 mm2 dropped (detached villi and epithelium strips). The mask
enlarged by --margin µm decides about the tiles: a tile is kept if at least --min-mucosa of its area lies in the enlarged
mask, at least --min-core in the mask itself, and at least --min-tissue of it is tissue. A tile at the edge of the mask still
holds some muscle or submucosa: mucosa_mask.png can be used to drop detections outside the mucosa.

Grid: anchored at the slide's corner (0, 0) with a last row and column flush with the slide's edge, so the same slide always
gives the same tiles. Tile side in slide pixels = round(px * um / um_src); stride = side * (1 - overlap). Tile = area average
(cv2.INTER_AREA) of the slide pixels, the method of the patch tool.

Why 2,560 px (1.28 mm): the mucosa (villi + crypt zone) is at most about 0.9 mm thick on these slides (90th percentile of
the local thickness 0.66 to 0.91 mm; with the lymphoid tissue 1.0 to 1.2 mm), so villi and crypt bases are in one view; the
overlap of 0.64 mm leaves every crypt and gland whose bounding box is at most 0.64 mm on each side whole in at least one tile
(99 % of the training crypts are below 0.62 mm, longest 0.63 mm in ileum, 0.85 mm in IHC); the most common large training
photo is 1.31 mm wide.
"""
import argparse
import csv
import json
import multiprocessing as mp
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[3]
Image.MAX_IMAGE_PIXELS = None
MASK_SCALE = 8                     # mask and tile shares are measured on a 1/8 copy of the slide
SLIDE = {}                         # the slide's full-size pixels, shared with the workers (fork)


def mask_of(slide, um_src):
    """1/8 copy of a slide, its mucosa and tissue masks, µm per pixel of the copy, the density threshold, the full size."""
    from skimage.color import rgb2hed
    from skimage.filters import threshold_otsu
    im = Image.open(slide)
    full = im.size
    im.draft("RGB", (full[0] // MASK_SCALE, full[1] // MASK_SCALE))
    a = np.asarray(im.convert("RGB"))
    um8 = um_src * full[0] / a.shape[1]

    def px(um):                                                                      # µm -> pixels of the copy
        return max(1, int(round(um / um8)))
    dens = cv2.GaussianBlur(rgb2hed(a)[..., 0].astype(np.float32), (0, 0), 30 / um8)
    sat = a.max(2).astype(int) - a.min(2).astype(int)
    tissue = cv2.GaussianBlur(((sat > 20) & (a.mean(2) < 228)).astype(np.float32), (0, 0), 20 / um8) > 0.35
    inner = tissue & (cv2.blur(tissue.astype(np.float32), (px(80), px(80))) > 0.6)
    vals = dens[inner]
    thr = float(threshold_otsu(np.clip(vals, 0, np.percentile(vals, 99))))
    m = (dens > thr) & tissue
    m = ndi.binary_closing(m, iterations=px(60))
    m = ndi.binary_fill_holes(m)
    m = ndi.binary_opening(m, iterations=px(25))
    lab, k = ndi.label(m)
    sz = ndi.sum_labels(np.ones_like(m, int), lab, np.arange(1, k + 1))
    m = np.isin(lab, np.flatnonzero(sz * (um8 / 1000) ** 2 > 0.08) + 1)
    return a, m, tissue, um8, thr, full


def positions(length, side, stride):
    """Start positions along one axis: 0, stride, 2 stride, ... and one flush with the edge."""
    p = list(range(0, max(1, length - side + 1), stride))
    if p[-1] + side < length:
        p.append(length - side)
    return p


def write_tile(job):
    """One tile: crop of the shared slide pixels -> area average -> PNG + coordinates JSON."""
    x0, y0, side, out_px, um_src, um, name, folder, meta, share = job
    tile = cv2.resize(SLIDE["a"][y0:y0 + side, x0:x0 + side], (out_px, out_px), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(folder / f"{name}.png"), tile[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 4]):
        raise RuntimeError(f"could not write {folder / name}.png")
    box = {"x": x0, "y": y0, "width": side, "height": side, "right_exclusive": x0 + side, "bottom_exclusive": y0 + side}
    d = {"schema": "GeneST patch export v3", "created_utc": datetime.now(timezone.utc).isoformat(), "generator": "src/preprocessing/visium/make_visium_tiles.py",
         "source_image": meta["source"], "source_backend": "pillow", "source_scene": 0, "source_channel": 0, "source_z_plane": None, "source_z_planes_available": 1,
         "source_pixel_size_um": um_src, "source_dimensions": {"width": meta["w"], "height": meta["h"], "mosaic_origin_x": 0, "mosaic_origin_y": 0},
         "crop_relative_to_image": box, "crop_in_source_coordinate_space": box, "resolution_level": 0, "spatial_scale": out_px / side, "pixel_encoding": "uint8 RGB",
         "export": {"focus_mode": "current", "downsample_factor": side / out_px, "downsample_method": "area average", "target_pixel_size_um": um,
                    "output_pixel_size_um": side * um_src / out_px, "output_format": "png", "encoding": "PNG (lossless)", "lossless": True, "jpeg_quality": None, "z_plane_used": None,
                    "output_width": out_px, "output_height": out_px, "white_balance": {"applied": False},
                    "quality": {"outside_scan_fraction": 0.0, "tissue_fraction": round(share[2], 4), "mucosa_fraction": round(share[1], 4), "mucosa_with_margin_fraction": round(share[0], 4)}},
         "output_image": f"{name}.png", "source_file_format": "JPEG", "source_pixel_mode": "RGB"}
    (folder / f"{name}_coordinates.json").write_text(json.dumps(d, indent=1))
    return name


def overview(img8, mask, dil, tiles, side, f8):
    """1/32 picture of the slide: tile frames blue, mucosa outline green, enlarged mucosa red."""
    ov = cv2.resize(img8, (img8.shape[1] // 4, img8.shape[0] // 4), interpolation=cv2.INTER_AREA)[..., ::-1].copy()
    for x0, y0, *_ in tiles:
        cv2.rectangle(ov, (int(round(x0 * f8 / 4)), int(round(y0 * f8 / 4))), (int(round((x0 + side) * f8 / 4)), int(round((y0 + side) * f8 / 4))), (200, 120, 0), 1)
    for arr, col in ((mask, (0, 160, 0)), (dil, (0, 0, 220))):
        c = cv2.resize(arr.astype(np.uint8), (ov.shape[1], ov.shape[0]), interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, col, 2)
    return ov


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tissue", default="small_intestine")
    ap.add_argument("--slides", nargs="+", required=True)
    ap.add_argument("--um-src", type=float, required=True, help="pixel size of the slide image, µm/px")
    ap.add_argument("--um", type=float, default=0.5, help="pixel size of the tiles")
    ap.add_argument("--tile", type=int, default=2560, help="tile side in output pixels (2560 = 1.28 mm)")
    ap.add_argument("--overlap", type=int, default=50, help="percent")
    ap.add_argument("--margin", type=float, default=250.0, help="µm added around the mucosa before tiles are chosen")
    ap.add_argument("--min-mucosa", type=float, default=0.10, help="least share of a tile in the enlarged mucosa")
    ap.add_argument("--min-core", type=float, default=0.01, help="least share of a tile in the mucosa mask itself")
    ap.add_argument("--min-tissue", type=float, default=0.10, help="least share of a tile that is tissue")
    ap.add_argument("--ext", default=".jpg")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--redo", action="store_true", help="write into an existing slide folder (files of the same name are replaced)")
    ap.add_argument("--dry-run", action="store_true", help="choose the tiles and report; no tile is written")
    ap.add_argument("--preview", help="with --dry-run: folder for the overview pictures")
    a = ap.parse_args()
    root = ROOT / "dataset" / "derived" / "v3" / "inference" / f"tiles_{a.tile}px_ov{a.overlap}"
    src = ROOT / "dataset" / "inference_dataset" / a.tissue
    for s in a.slides:
        if not (src / f"{s}{a.ext}").is_file():
            sys.exit(f"missing slide: {src / f'{s}{a.ext}'}")
        if (root / a.tissue / s).exists() and not (a.redo or a.dry_run):
            sys.exit(f"{root / a.tissue / s} exists already: --redo to write into it")
    side = int(round(a.tile * a.um / a.um_src))                                      # tile side in slide pixels
    stride = max(1, int(round(side * (1 - a.overlap / 100))))
    print(f"tile {a.tile} px = {side} slide px = {side * a.um_src / 1000:.3f} mm; stride {stride} px = {stride * a.um_src / 1000:.3f} mm; tile pixel {side * a.um_src / a.tile:.6f} µm", flush=True)
    summary = []
    for s in a.slides:
        t0 = time.time()
        path = src / f"{s}{a.ext}"
        img8, mask, tissue, um8, thr, (W, H) = mask_of(path, a.um_src)
        dil = ndi.binary_dilation(mask, iterations=max(1, int(round(a.margin / um8))))
        f8 = img8.shape[1] / W                                                       # pixels of the 1/8 copy per slide pixel
        tiles, covered = [], np.zeros_like(mask)
        for y0 in positions(H, side, stride):
            for x0 in positions(W, side, stride):
                bx, by, bs = int(round(x0 * f8)), int(round(y0 * f8)), max(1, int(round(side * f8)))
                w = (slice(by, by + bs), slice(bx, bx + bs))
                share = float(dil[w].mean()), float(mask[w].mean()), float(tissue[w].mean())
                if share[0] >= a.min_mucosa and share[1] >= a.min_core and share[2] >= a.min_tissue:
                    tiles.append((x0, y0, *share))
                    covered[w] = True
        mm2 = (um8 / 1000) ** 2
        cov = float((covered & mask).sum() / max(1, mask.sum()))
        cov_dil = float((covered & dil & tissue).sum() / max(1, (dil & tissue).sum()))
        print(f"{s}: density threshold {thr:.4f}; mucosa {mask.sum() * mm2:.2f} mm2 (with {a.margin:g} µm margin {dil.sum() * mm2:.2f}), tissue {tissue.sum() * mm2:.2f} mm2; {len(tiles)} tiles "
              f"cover {100 * cov:.1f} % of the mucosa and {100 * cov_dil:.1f} % of the tissue in its margin; {time.time() - t0:.0f} s", flush=True)
        summary.append((s, len(tiles)))
        ov = overview(img8, mask, dil, tiles, side, f8)
        if a.dry_run:
            if a.preview:
                Path(a.preview).mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(Path(a.preview) / f"overview_{s}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
            continue
        out, info = root / a.tissue / s, root / "_info" / a.tissue / s
        out.mkdir(parents=True, exist_ok=True)
        info.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(info / "overview.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(info / "mucosa_mask.png"), mask.astype(np.uint8) * 255)
        SLIDE["a"] = np.asarray(Image.open(path).convert("RGB"))
        if SLIDE["a"].shape[:2] != (H, W):
            sys.exit(f"{path}: size {SLIDE['a'].shape} is not {H} x {W}")
        meta = {"source": str(path.relative_to(ROOT)), "w": W, "h": H}
        jobs, rows = [], []
        for x0, y0, *share in tiles:
            name = f"{s}_x{x0:05d}_y{y0:05d}"
            jobs.append((x0, y0, side, a.tile, a.um_src, a.um, name, out, meta, share))
            rows.append((name, x0, y0, x0 + side, y0 + side, side, round(share[1], 4), round(share[0], 4), round(share[2], 4)))
        with mp.get_context("fork").Pool(min(a.workers, max(1, len(jobs)))) as pool:
            for k, _ in enumerate(pool.imap_unordered(write_tile, jobs), 1):
                if k % 20 == 0 or k == len(jobs):
                    print(f"   {s}: {k}/{len(jobs)} tiles, {time.time() - t0:.0f} s", flush=True)
        SLIDE.clear()
        with open(info / "tiles.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["tile", "x0", "y0", "x1", "y1", "side_slide_px", "mucosa_share", "mucosa_with_margin_share", "tissue_share"])
            w.writerows(rows)
        (info / "tiling.json").write_text(json.dumps({
            "slide": meta["source"], "slide_size_px": [W, H], "um_src": a.um_src, "um": a.um, "tile_px": a.tile, "overlap_percent": a.overlap, "tile_side_slide_px": side,
            "stride_slide_px": stride, "mucosa_density_threshold": thr, "margin_um": a.margin, "min_mucosa": a.min_mucosa, "min_core": a.min_core, "min_tissue": a.min_tissue,
            "mask_um_per_px": um8, "mucosa_mm2": float(mask.sum() * mm2), "tissue_mm2": float(tissue.sum() * mm2), "n_tiles": len(tiles), "share_of_mucosa_covered": cov,
            "share_of_tissue_in_the_margin_covered": cov_dil, "script": "src/preprocessing/visium/make_visium_tiles.py", "command": " ".join(sys.argv),
            "made_utc": datetime.now(timezone.utc).isoformat()}, indent=1))
        print(f"   {s}: {len(tiles)} tiles -> {out} in {time.time() - t0:.0f} s", flush=True)
    print("done:", "; ".join(f"{s} {n} tiles" for s, n in summary), "(dry run, no tile written)" if a.dry_run else "")


if __name__ == "__main__":
    main()
