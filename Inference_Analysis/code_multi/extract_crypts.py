#!/usr/bin/env python
"""Step 3: barcodes, expression and pictures of every predicted crypt. CPU, env sc_model.
A copy of small_intestine_A1/code/extract_crypts.py; the only change: a sample without the annotation gets three picture panels (no annotated-mask panel).

   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 /path/to/envs/sc_model/bin/python code_multi/extract_crypts.py [--only fm/uni2h_frozen_raw_rgb/averaged] [--workers 24]

For every <sample>/results/<category>/<model>/<weights>/<patch set>/crypts_slide.json (step 2), next to it:
  extracted_regions/crypts/<patch>_crypt_<id>_extracted.png        4 panels: crop, crop with the predicted mask, crop with the annotated mask(s), crop with the spots coloured by cluster
                                                                   (3 panels without the annotated mask on a slide without annotation)
                           <patch>_crypt_<id>_scanpy.png           the same spots with scanpy on the slide
                           <patch>_crypt_<id>_spot_barcodes.csv    tag_number, barcode, cluster, spot_color_hex, array_row, array_col, pixel_x, pixel_y
                           <patch>_crypt_<id>_adata.h5ad           the crypt's spots with all genes of step 1, clusters, tag_number; tissue image only in low resolution (common.load_crypt)
                           <patch>_crypt_<id>_mask_coords.json     the outline(s) in slide pixels
  barcode_visualizations/all_crypts_barcodes_clustered.png, _outline.png
  patches_with_all_spots/<patch>_all_spots_clustered.png, _outline.png, _barcodes.csv
  crypts.csv                                                       one row per predicted crypt, also those without a spot
Rule for a barcode, unchanged: a spot (that passed the filter of step 1) belongs to a crypt when its circle (spot_diameter_fullres, the 65 µm of Space Ranger) touches the crypt's outline
region on the slide. A spot can belong to two neighbouring crypts. A crypt without such a spot gets no files (as before); it is listed in crypts.csv.
Only U-shaped crypts are written. Spots are drawn to scale. A spot that lies in two crypts is drawn and listed once per patch (column crypts). Pictures are written at --dpi 150.
The h5ad files hold the tissue image at 594 x 600 px (key lowres, fits tissue_lowres_scalef); --images keeps both images of the spatial folder (104 MB per file).
The annotated mask = the annotated crypts of the same patch, green; the one that the prediction matches (overlap >= 0.5) is filled stronger.
A finished result has the file DONE and is skipped; --redo does it again; --pictures-only draws the _extracted.png files of finished results again and nothing else."""
import argparse
import csv
import json
import sys
import time
import traceback
import warnings
from multiprocessing import Pool
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
from PIL import Image as PILImage  # noqa: E402
from shapely.geometry import Point, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.prepared import prep  # noqa: E402
from shapely.validation import make_valid  # noqa: E402

from common import ANNOTATED, ANNOTATION, RESULTS, SAMPLE, SPOTS, to_patch  # noqa: E402

warnings.filterwarnings("ignore")
PILImage.MAX_IMAGE_PIXELS = None
A, EVERY, OPT, IMAGES = None, None, None, {}                    # spots that passed the filter (AnnData), all spots on tissue (table), options, images for the h5ad files; filled once, shared by the workers


def load_spots():
    global A, EVERY, IMAGES
    A = sc.read_h5ad(SPOTS / "spots_clustered.h5ad")
    EVERY = pd.read_csv(SPOTS / "spots.csv", index_col=0)
    s = A.uns["spatial"][SAMPLE]
    if OPT.images:
        IMAGES = dict(s["images"])
    else:                                                       # the tissue at the size that tissue_lowres_scalef is made for (600 px high), in 256 steps
        hi = s["images"]["hires"]
        k = s["scalefactors"]["tissue_lowres_scalef"] / s["scalefactors"]["tissue_hires_scalef"]
        lo = cv2.resize(hi, (round(hi.shape[1] * k), round(hi.shape[0] * k)), interpolation=cv2.INTER_AREA)
        IMAGES = {"lowres": (np.round(lo * 255) / 255).astype(np.float32)}
    s["images"] = {"hires": s["images"]["hires"]}               # what scanpy draws


def region_of(polys):
    """Outlines in slide pixels -> one shape (polygons with at least 3 points, joined when there are several); an invalid outline is repaired."""
    p = [Polygon(q) for q in polys if len(q) >= 3]
    if not p:
        return None
    p = [x if x.is_valid else make_valid(x) for x in p]
    return unary_union(p) if len(p) > 1 else p[0]


def spots_in(region, xy, radius):
    """Spots whose circle touches the region (the old rule: bounding box first, then circle against region)."""
    b = region.bounds
    near = (xy[:, 0] + radius >= b[0]) & (xy[:, 0] - radius <= b[2]) & (xy[:, 1] + radius >= b[1]) & (xy[:, 1] - radius <= b[3])
    g = prep(region)
    mask = np.zeros(len(xy), dtype=bool)
    for i in np.where(near)[0]:
        mask[i] = g.intersects(Point(xy[i]).buffer(radius))
    return mask


def spot_table(a, colours, crypts=None):
    rows = []
    for k in range(len(a)):
        c = a.obs["cluster"].values[k]
        x, y = a.obsm["spatial"][k]
        rows.append({"tag_number": k + 1, "barcode": a.obs_names[k], "cluster": c, "spot_color_hex": mcolors.to_hex(colours[c]), "array_row": a.obs["array_row"].values[k], "array_col": a.obs["array_col"].values[k],
                     "pixel_x": x, "pixel_y": y, **({} if crypts is None else {"crypts": ";".join(str(i) for i in crypts[a.obs_names[k]])})})
    return pd.DataFrame(rows)


def tags(ax, xy, size, pad):
    for k in range(len(xy)):
        ax.annotate(str(k + 1), (xy[k, 0], xy[k, 1]), fontsize=size, fontweight="bold", color="black", ha="center", va="center",
                    bbox=dict(boxstyle=f"round,pad={pad}", facecolor="white", edgecolor="black", alpha=0.8), annotation_clip=True)


def save(path):
    plt.savefig(path, dpi=OPT.dpi, bbox_inches="tight", facecolor="white")
    plt.close("all")


def scanpy_picture(a, path, title, tag_size=None, outline=False, size=(10, 10)):
    sc.set_figure_params(facecolor="white", figsize=size)
    if outline:
        sc.pl.spatial(a, add_outline=True, show=False, title=title)
    else:
        sc.pl.spatial(a, color="cluster", show=False, title=title)
    if tag_size:                                                # scanpy draws in pixels of the hires image
        tags(plt.gca(), a.obsm["spatial"] * a.uns["spatial"][SAMPLE]["scalefactors"]["tissue_hires_scalef"], tag_size, 0.2 if tag_size > 8 else 0.15)
    save(path)


def annotated_crypts(short):
    """{patch file: [(id, outlines in slide pixels)]} of the annotated crypts of a patch set."""
    f = RESULTS / ANNOTATION[0] / ANNOTATION[1] / "reference" / short / "crypts_slide.json"
    return {p["patch_name"]: [(x["detection_id"], x["segmentation_wsi"]) for x in p["detections"]] for p in json.loads(f.read_text())["patches"]} if f.is_file() else {}


def crypt_picture(img, info, d, a, colours, stem, path, radius, ann):
    """Four panels: the crop, the predicted mask, the annotated mask(s), the spots with their clusters (drawn to scale)."""
    sx, sy = info["original_width"] / info["output_width"], info["original_height"] / info["output_height"]
    H, W = img.shape[:2]
    polys = [np.array(to_patch(q, info)) for q in d["segmentation_wsi"] if len(q) >= 3]
    xy = np.array(to_patch(a.obsm["spatial"], info))
    rx = radius / sx
    q = np.vstack(polys)
    x0, y0, x1, y1 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
    px, py = 0.1 * (x1 - x0), 0.1 * (y1 - y0)                                   # 10 % padding as before, and far enough that every spot is seen whole
    x0, y0, x1, y1 = min(x0 - px, (xy[:, 0] - rx).min()), min(y0 - py, (xy[:, 1] - rx).min()), max(x1 + px, (xy[:, 0] + rx).max()), max(y1 + py, (xy[:, 1] + rx).max())
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(np.ceil(x1)) + 1), min(H, int(np.ceil(y1)) + 1)
    crop = img[y0:y1, x0:x1]
    off = np.array([x0, y0])
    plt.ioff()
    n_ax = 4 if ANNOTATED else 3                                                 # without the annotation: no annotated-mask panel
    fig, axes = plt.subplots(1, n_ax, figsize=(8 * n_ax, 8))
    for ax in axes:
        ax.imshow(crop)
        ax.axis("off")
        ax.grid(False)
    axes[0].set_title(f"{stem}\nCrypt {d['detection_id']} - Original Crop", fontsize=12, fontweight="bold")
    for p in polys:
        axes[1].add_patch(mpatches.Polygon(p - off, fill=True, facecolor=(1, 1, 0, 0.3), edgecolor="none"))
        axes[-1].add_patch(mpatches.Polygon(p - off, fill=False, edgecolor="yellow", linewidth=2, linestyle="--"))
    m = d.get("annotation") or {}
    inside = 0
    for k, polys_k in (ann if ANNOTATED else []):
        for p in polys_k:
            q_ = np.array(to_patch(p, info)) - off
            if q_[:, 0].max() < 0 or q_[:, 1].max() < 0 or q_[:, 0].min() > crop.shape[1] or q_[:, 1].min() > crop.shape[0]:
                continue
            inside += 1
            hit = k == m.get("annotated_crypt")
            axes[2].add_patch(mpatches.Polygon(q_, fill=True, facecolor=(0.0, 0.85, 0.2, 0.42 if hit else 0.16), edgecolor=(0.0, 0.55, 0.15), linewidth=2.5 if hit else 1.5, linestyle="-" if hit else "--"))
    if ANNOTATED:
        if m.get("right"):
            note = f"overlap {m['best_iou']:.2f} with the annotated crypt: right"
        elif m.get("best_iou", 0) > 0:
            note = f"best overlap with an annotated crypt {m['best_iou']:.2f}: " + ("not matched" if m["best_iou"] >= 0.5 else "below 0.5, false")
        else:
            note = "no annotated crypt here" if not inside else "no overlap with an annotated crypt: false"
        axes[2].set_title(f"Annotated Mask Overlay\n{note}", fontsize=12, fontweight="bold")
    axes[1].set_title(f"Predicted Mask Overlay (score {d['confidence']:.3f})", fontsize=12, fontweight="bold")
    cl = a.obs["cluster"].values
    for k in range(len(a)):
        axes[-1].add_patch(mpatches.Circle(xy[k] - off, rx, facecolor=mcolors.to_rgba(colours[cl[k]], 0.75), edgecolor="white", linewidth=2))
    tags(axes[-1], xy - off, 10, 0.2)
    axes[-1].set_title(f"Barcodes by Cluster\n{len(a)} spots", fontsize=12, fontweight="bold")
    axes[-1].legend(handles=[mpatches.Patch(color=colours[c], label=f"{k + 1}: {c}") for k, c in enumerate(cl)], loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0, fontsize=9, title="Tag: Cluster", title_fontsize=10)
    for ax in axes:
        ax.set_xlim(-0.5, crop.shape[1] - 0.5)
        ax.set_ylim(crop.shape[0] - 0.5, -0.5)
    plt.tight_layout()
    save(path)


COLUMNS = ("category", "model", "title", "weights", "patch_set", "patch_name", "crypt_id", "confidence", "area_um2", "length_um", "touches_patch_border", "duplicate_of", "annotation_best_iou", "annotation_right",
           "centroid_x", "centroid_y", "spots_on_tissue", "spots", "spots_center_inside", "clusters", "barcodes", "median_counts", "median_genes")


def pictures_only(path, J, ann, t0):
    """The _extracted.png files of a finished result again (same spots, read from crypts.csv)."""
    reg = path.parent / "extracted_regions" / "crypts"
    radius = A.uns["spatial"][SAMPLE]["scalefactors"]["spot_diameter_fullres"] / 2
    colours = dict(zip(A.obs["cluster"].cat.categories, A.uns["cluster_colors"]))
    rows = {(r["patch_name"], int(r["crypt_id"])): r for r in csv.DictReader(open(path.parent / "crypts.csv"))}
    n = 0
    for p in J["patches"]:
        img = None
        for d in p["detections"]:
            b = rows[(p["patch_name"], d["detection_id"])]["barcodes"]
            if not b:
                continue
            a = A[b.split(";")].copy()
            img = np.array(PILImage.open(p["patch_image"]).convert("RGB")) if img is None else img
            stem = Path(p["patch_name"]).stem
            crypt_picture(img, p["patch_info"], d, a, colours, stem, reg / f"{stem}_crypt_{d['detection_id']}_extracted.png", radius, ann.get(p["patch_name"], []))
            n += 1
    with open(path.parent / "DONE", "a") as fh:
        fh.write(f"{time.strftime('%F %T')} {n} extracted pictures drawn again (four panels, with the annotated mask), {OPT.dpi} dpi\n")
    return str(path.parent), len(rows), n, 0, n, time.time() - t0


def one(path):
    """One result folder (one model, one weights file, one patch set)."""
    t0 = time.time()
    out = path.parent
    J = json.loads(path.read_text())
    base = dict(category=J["category"], model=J["model"], title=J["title"], weights=J["weights"], patch_set=J["patch_set"])
    ann = annotated_crypts(J["patch_set"])
    if OPT.pictures_only:
        return pictures_only(path, J, ann, t0)
    reg, vis, ov = out / "extracted_regions" / "crypts", out / "barcode_visualizations", out / "patches_with_all_spots"
    for d in (reg, vis, ov):
        d.mkdir(parents=True, exist_ok=True)
    radius = A.uns["spatial"][SAMPLE]["scalefactors"]["spot_diameter_fullres"] / 2
    colours = dict(zip(A.obs["cluster"].cat.categories, A.uns["cluster_colors"]))
    xy, xy_all = A.obsm["spatial"].astype(float), EVERY[["pixel_x", "pixel_y"]].to_numpy(float)
    rows, all_spots, n_files = [], {}, 0
    for p in J["patches"]:
        if not p["num_detections"]:
            continue
        stem, info, img, here = Path(p["patch_name"]).stem, p["patch_info"], None, {}
        for d in p["detections"]:
            r = region_of(d["segmentation_wsi"])
            row = dict(base, patch_name=p["patch_name"], crypt_id=d["detection_id"], confidence=d["confidence"], area_um2=d.get("area_um2", ""), length_um=d.get("length_um", ""), touches_patch_border=d.get("touches_patch_border", ""),
                       duplicate_of="" if not d.get("duplicate_of") else f"{Path(d['duplicate_of']['patch_name']).stem}_crypt_{d['duplicate_of']['detection_id']}", annotation_best_iou=d.get("annotation", {}).get("best_iou", ""),
                       annotation_right="" if "annotation" not in d else int(d["annotation"]["right"]), centroid_x=d.get("centroid_wsi", ("", ""))[0], centroid_y=d.get("centroid_wsi", ("", ""))[1], spots_on_tissue=0, spots=0,
                       spots_center_inside=0, clusters="", barcodes="", median_counts="", median_genes="")
            rows.append(row)
            if r is None or r.is_empty:
                continue
            row["spots_on_tissue"] = int(spots_in(r, xy_all, radius).sum())
            mask = spots_in(r, xy, radius)
            if not mask.sum():
                continue                                                        # no barcode found: no files
            a = A[mask].copy()
            g = prep(r)
            row.update(spots=int(mask.sum()), spots_center_inside=int(sum(g.contains(Point(q)) for q in a.obsm["spatial"])), clusters=";".join(f"{k}:{v}" for k, v in a.obs["cluster"].astype(str).value_counts().sort_index().items()),
                       barcodes=";".join(a.obs_names), median_counts=round(float(a.obs["total_counts"].median()), 1), median_genes=round(float(a.obs["n_genes_by_counts"].median()), 1))
            for b in a.obs_names:
                here.setdefault(b, []).append(d["detection_id"])
                all_spots.setdefault(b, 0)
            name = f"{stem}_crypt_{d['detection_id']}"
            spot_table(a, colours).to_csv(reg / f"{name}_spot_barcodes.csv", index=False)
            (reg / f"{name}_mask_coords.json").write_text(json.dumps(d["segmentation_wsi"]))
            pic = a.uns["spatial"][SAMPLE].pop("images")
            b = a.copy()
            a.uns["spatial"][SAMPLE]["images"] = pic
            b.obs["tag_number"] = [k + 1 for k in range(len(b))]                # same numbering as the CSV
            b.uns["spatial"][SAMPLE]["images"] = IMAGES
            b.uns["crypt"] = dict(base, patch_name=p["patch_name"], crypt_id=int(d["detection_id"]), confidence=float(d["confidence"]))
            b.write_h5ad(reg / f"{name}_adata.h5ad", compression="gzip")
            n_files += 3
            if not OPT.no_pictures:
                if img is None:
                    img = np.array(PILImage.open(p["patch_image"]).convert("RGB"))
                crypt_picture(img, info, d, a, colours, stem, reg / f"{name}_extracted.png", radius, ann.get(p["patch_name"], []))
                scanpy_picture(a, reg / f"{name}_scanpy.png", f"{stem} - Crypt {d['detection_id']}\n{len(a)} spots", tag_size=9)
                n_files += 2
        if here:
            a = A[[b for b in A.obs_names if b in here]].copy()
            spot_table(a, colours, here).to_csv(ov / f"{stem}_all_spots_barcodes.csv", index=False)
            if not OPT.no_pictures:
                scanpy_picture(a, ov / f"{stem}_all_spots_clustered.png", f"{stem}\n{len(a)} spots total", tag_size=7, size=(12, 12))
                scanpy_picture(a, ov / f"{stem}_all_spots_outline.png", f"{stem} - Outline", tag_size=7, outline=True, size=(12, 12))
    if all_spots and not OPT.no_pictures:
        a = A[[b for b in A.obs_names if b in all_spots]].copy()
        scanpy_picture(a, vis / "all_crypts_barcodes_clustered.png", f"All Crypts - {len(a)} spots")
        scanpy_picture(a, vis / "all_crypts_barcodes_outline.png", "All Crypts - Outline", outline=True)
    with open(out / "crypts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out / "DONE").write_text(f"{time.strftime('%F %T')} {len(rows)} crypts, {sum(r['spots'] > 0 for r in rows)} with spots, {len(all_spots)} different spots, pictures {'no' if OPT.no_pictures else f'{OPT.dpi} dpi'}, {time.time() - t0:.0f} s\n")
    return str(out), len(rows), sum(r["spots"] > 0 for r in rows), len(all_spots), n_files, time.time() - t0


def safe(path):
    try:
        return one(path)
    except Exception:
        return str(path.parent), traceback.format_exc()


def main():
    global OPT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="only result folders whose path below results/ contains this text")
    ap.add_argument("--root", default=str(RESULTS), help="folder with the crypts_slide.json files (default: results/)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--images", action="store_true", help="keep both tissue images in every h5ad, as the old files (22 MB each instead of 3 MB)")
    ap.add_argument("--no-pictures", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--pictures-only", action="store_true")
    OPT = ap.parse_args()
    root = Path(OPT.root)
    jobs = [p for p in sorted(root.glob("*/*/*/*/crypts_slide.json")) if OPT.only in str(p.relative_to(root)) and ((p.parent / "DONE").is_file() if OPT.pictures_only else OPT.redo or not (p.parent / "DONE").is_file())]
    jobs.sort(key=lambda p: -json.loads(p.read_text())["total_detections"])
    load_spots()
    print(f"{len(jobs)} result folders to do, {OPT.workers} workers, {OPT.dpi} dpi", flush=True)
    t0, bad = time.time(), 0
    with Pool(OPT.workers, maxtasksperchild=4) as pool:
        for k, r in enumerate(pool.imap_unordered(safe, jobs, chunksize=1), 1):
            if len(r) == 2:
                bad += 1
                print(f"[{k}/{len(jobs)}] FAILED {r[0]}\n{r[1]}", flush=True)
            else:
                print(f"[{k}/{len(jobs)}] {r[0].split('/results/')[-1]}: {r[1]} crypts, {r[2]} with spots, {r[3]} spots, {r[5]:.0f} s", flush=True)
    print(f"finished in {(time.time() - t0) / 60:.1f} min, {bad} failed", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
