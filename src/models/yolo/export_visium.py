#!/usr/bin/env python
"""Export a YOLO inference result (yolo.infer) as one JSON file per slide, with the outlines in slide pixels.

  cd Gene_ST; PYTHONNOUSERSITE=1 PYTHONPATH=src:src/models python -m yolo.export_visium --result results/yolo/v3/<infer run> \\
      --slide dataset/inference_dataset/small_intestine/A1.jpg --slide-um-per-px 0.1721 [--merge-iou 0.5] [--min-part-px 50]

The spot analysis of the first version reads ONE master JSON per slide and assigns Visium spots from detection['sam_segmentation_wsi']
(lists of [x, y] polygons in full-resolution slide pixels). This writes that schema with OUR polygons:
  * sam_segmentation_{original_patch,wsi} AND yolo_segmentation_{original_patch,wsi}: the same YOLO polygons (the
    sam_* names only for compatibility; refinement_method says so). *_resized fields are not written (unused).
  * polygons = every external contour of the detection's mask (cv2 CHAIN_APPROX_NONE: every boundary pixel), parts
    smaller than --min-part-px dropped, holes filled; filling the polygons gives back exactly the exported mask.
  * extra fields (the first version ignores them): area_px, area_um2 (slide pixels), centroid_wsi, pixels_file, merged_from,
    score_threshold.
Also writes, per detection, every slide pixel of the mask: pixels/<patch>_<class>_<id>_pixels.npz (xy int32 (N, 2),
x = column, y = row); a QuPath GeoJSON; and export_summary.md.
Patch -> slide mapping, per patch, from the inference input folder:
  patch_coords.txt (patch_name xmin ymin xmax ymax width height; 1:1 crops): X = xmin + u, Y = ymin + v;
  <stem>_coordinates.json (GeneST patch export v3): X = crop.x + u * crop.width / output_width (same for Y).
For scaled patches the slide-frame pixels are the slide pixels covered by the mapped polygons.
Overlapping patches: detections of the same class from different patches with slide-pixel IoU >= --merge-iou are
merged: the higher-scoring one is kept (its patch and id), the others listed in merged_from.
Only detections at or above the run's validated best-F1 threshold per class are exported (as infer.py's tables).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

SRC = Path(__file__).resolve().parents[2]
for p in (SRC, SRC / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from genest.runs import now, sha256  # noqa: E402

CLASS = {1: "crypt", 2: "gland"}


def read_mapping(folder):
    """{patch file name: (x0, y0, sx, sy)} from patch_coords.txt and/or *_coordinates.json (export v3), next to the patches or, for a
    folder called Images (annotated sets), in ../metadata."""
    folder = Path(folder)
    if folder.name == "Images" and not (folder / "patch_coords.txt").is_file() and not any(folder.glob("*_coordinates.json")) and (folder.parent / "metadata").is_dir():
        folder = folder.parent / "metadata"
    out = {}
    pc = folder / "patch_coords.txt"
    if pc.is_file():
        rows = [ln.split() for ln in pc.read_text().splitlines() if ln.strip()]
        head = rows[0]
        for r in rows[1:]:
            d = dict(zip(head[1:], map(float, r[1:])))
            out[r[0]] = (d["xmin"], d["ymin"], 1.0, 1.0)
    for j in sorted(folder.glob("*_coordinates.json")):
        d = json.loads(j.read_text())
        c, e = d["crop_in_source_coordinate_space"], d["export"]
        name = Path(d.get("output_image", "")).name or j.name.replace("_coordinates.json", ".png")
        out[name] = (float(c["x"]), float(c["y"]), c["width"] / e["output_width"], c["height"] / e["output_height"])
    return out


def mask_parts(mask, min_part_px):
    """External contours (every boundary pixel) of the parts >= min_part_px, and the hole-filled mask they bound."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if len(c) >= 3]
    filled = np.zeros(mask.shape, np.uint8)
    keep = []
    for c in cs:
        one = np.zeros(mask.shape, np.uint8)
        cv2.drawContours(one, [c], -1, 1, thickness=-1)
        if int(one.sum()) >= min_part_px:
            keep.append(c.reshape(-1, 2))
            filled |= one
    return keep, filled.astype(bool)


def slide_pixels(parts_patch, filled, x0, y0, sx, sy):
    """Every slide pixel of the detection: 1:1 patches -> mask pixels + offset; scaled patches -> pixels covered by
    the polygons mapped to the slide frame. Returns (xy int32 (N, 2), polygons in slide coordinates)."""
    polys = [np.stack([x0 + p[:, 0] * sx, y0 + p[:, 1] * sy], 1) for p in parts_patch]
    if sx == 1.0 and sy == 1.0:
        ys, xs = np.nonzero(filled)
        return np.stack([xs + int(round(x0)), ys + int(round(y0))], 1).astype(np.int32), polys
    allp = np.concatenate(polys)
    bx0, by0 = np.floor(allp.min(0)).astype(int)
    bx1, by1 = np.ceil(allp.max(0)).astype(int) + 1
    canvas = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
    cv2.fillPoly(canvas, [np.round((p - [bx0, by0]) * 16).astype(np.int32) for p in polys], 1, lineType=cv2.LINE_8, shift=4)
    ys, xs = np.nonzero(canvas)
    return np.stack([xs + bx0, ys + by0], 1).astype(np.int32), polys


def bbox_dict(x0, y0, x1, y1):
    return {"xmin": float(x0), "ymin": float(y0), "xmax": float(x1), "ymax": float(y1),
            "width": float(x1 - x0), "height": float(y1 - y0)}


def main():
    from PIL import Image
    from pycocotools import mask as mask_utils
    Image.MAX_IMAGE_PIXELS = None
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", required=True, help="yolo.infer output folder (results/yolo/v3/<name>_<stamp>)")
    ap.add_argument("--slide", required=True, help="full-resolution slide image the patches were cut from")
    ap.add_argument("--slide-um-per-px", type=float, required=True, help="µm per slide pixel (small intestine 0.1721)")
    ap.add_argument("--merge-iou", type=float, default=0.5)
    ap.add_argument("--min-part-px", type=int, default=50, help="drop mask parts smaller than this (patch pixels)")
    args = ap.parse_args()
    res = Path(args.result).resolve()
    rc = yaml.safe_load((res / "run_config.yaml").read_text())
    thr = {k.lower(): float(v) for k, v in rc["thresholds_best_f1"].items()}
    inp = Path(rc["input"])
    mapping = read_mapping(inp)
    preds = json.loads((res / "predictions.json").read_text())
    with Image.open(args.slide) as im:
        sw, sh = im.size
    out = res / "export"
    (out / "pixels").mkdir(parents=True, exist_ok=True)
    patches = sorted({p.name for p in inp.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".tif", ".tiff")})
    missing = [p for p in patches if p not in mapping]
    if missing:
        raise SystemExit(f"no slide mapping for {len(missing)} patches, e.g. {missing[:3]} (patch_coords.txt or "
                         "*_coordinates.json needed)")
    um2 = args.slide_um_per_px ** 2

    # 1) detections above the class threshold -> polygons and slide pixels
    per_patch_k = defaultdict(int)
    dets = []
    for d in preds:
        k = per_patch_k[d["patch"]]
        per_patch_k[d["patch"]] += 1
        cls = CLASS[d["category_id"]]
        if d["score"] < thr[cls]:
            continue
        m = mask_utils.decode(d["segmentation"]).astype(bool)
        parts, filled = mask_parts(m, args.min_part_px)
        if not parts:
            continue
        x0, y0, sx, sy = mapping[d["patch"]]
        xy, polys = slide_pixels(parts, filled, x0, y0, sx, sy)
        ys, xs = np.nonzero(filled)
        dets.append({"patch": d["patch"], "k": k, "cls": cls, "score": float(d["score"]), "parts": parts,
                     "polys": polys, "xy": xy, "bbox_patch": (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
                     "merged_from": []})

    # 2) merge duplicates from overlapping patches (same class, different patch, slide-pixel IoU >= merge_iou)
    lin = [np.unique(dd["xy"][:, 1].astype(np.int64) * sw + dd["xy"][:, 0]) for dd in dets]
    box = [(dd["xy"][:, 0].min(), dd["xy"][:, 1].min(), dd["xy"][:, 0].max(), dd["xy"][:, 1].max()) for dd in dets]
    order = sorted(range(len(dets)), key=lambda i: -dets[i]["score"])
    alive = set(range(len(dets)))
    for a_ in order:
        if a_ not in alive:
            continue
        for b_ in order:
            if b_ == a_ or b_ not in alive or dets[b_]["cls"] != dets[a_]["cls"] or dets[b_]["patch"] == dets[a_]["patch"]:
                continue
            A, B = box[a_], box[b_]
            if A[0] > B[2] or B[0] > A[2] or A[1] > B[3] or B[1] > A[3]:
                continue
            inter = np.intersect1d(lin[a_], lin[b_], assume_unique=True).size
            iou = inter / (lin[a_].size + lin[b_].size - inter)
            if iou >= args.merge_iou:
                alive.discard(b_)
                dets[a_]["merged_from"].append({"patch": dets[b_]["patch"], "detection_id": dets[b_]["k"],
                                                "confidence": dets[b_]["score"], "iou": round(float(iou), 4)})

    # 3) old-schema master JSON, pixel files, GeoJSON
    by_patch = defaultdict(list)
    feats = []
    for i in sorted(alive, key=lambda i: (dets[i]["patch"], dets[i]["k"])):
        dd = dets[i]
        x0, y0, sx, sy = mapping[dd["patch"]]
        stem = Path(dd["patch"]).stem
        pf = Path("pixels") / f"{stem}_{dd['cls']}_{dd['k']}_pixels.npz"
        np.savez_compressed(out / pf, xy=dd["xy"])
        bx0, by0, bx1, by1 = dd["bbox_patch"]
        poly_patch = [p.astype(float).round(3).tolist() for p in dd["parts"]]
        poly_wsi = [p.round(3).tolist() for p in dd["polys"]]
        xs, ys = dd["xy"][:, 0], dd["xy"][:, 1]
        det = {"detection_id": dd["k"], "class": dd["cls"], "confidence": dd["score"],
               "bbox_original_patch": bbox_dict(bx0, by0, bx1, by1),
               "bbox_wsi": bbox_dict(xs.min(), ys.min(), xs.max() + 1, ys.max() + 1),
               "sam_segmentation_original_patch": poly_patch, "sam_segmentation_wsi": poly_wsi,
               "yolo_segmentation_original_patch": poly_patch, "yolo_segmentation_wsi": poly_wsi,
               "area_px": int(len(xs)), "area_um2": round(len(xs) * um2, 2),
               "centroid_wsi": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
               "pixels_file": str(pf), "merged_from": dd["merged_from"], "score_threshold": thr[dd["cls"]]}
        by_patch[dd["patch"]].append(det)
        for ring in poly_wsi:
            feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + [ring[0]]]},
                          "properties": {"objectType": "detection", "classification": {"name": dd["cls"]},
                                         "patch": dd["patch"], "detection_id": dd["k"], "confidence": dd["score"],
                                         "area_um2": det["area_um2"]}})
    plist = []
    for name in patches:
        x0, y0, sx, sy = mapping[name]
        with Image.open(inp / name) as im:
            w, h = im.size
        ds = by_patch.get(name, [])
        plist.append({"patch_name": name, "patch_info": {"original_width": w, "original_height": h, "wsi_xmin": x0,
                                                          "wsi_ymin": y0, "wsi_xmax": x0 + w * sx, "wsi_ymax": y0 + h * sy},
                      "num_detections": len(ds), "refinement_method": "none (YOLO masks)", "detections": ds})
    master = {"wsi_info": {"name": Path(args.slide).name, "width": sw, "height": sh},
              "num_patches": len(plist), "total_detections": sum(p["num_detections"] for p in plist),
              "timestamp": now(),
              "refinement_method": "none: YOLO26m-seg masks, no SAM. sam_segmentation_* fields hold the YOLO polygons "
                                   "for compatibility with the old analysis (identical to yolo_segmentation_*)",
              "model": {"exp": rc.get("exp"), "model_run": rc.get("model_run"), "weights": rc.get("weights"),
                        "weights_sha256": rc.get("weights_sha256"), "inference_result": str(res)},
              "export": {"slide_um_per_px": args.slide_um_per_px, "merge_iou": args.merge_iou,
                         "min_part_px": args.min_part_px, "thresholds_best_f1": thr,
                         "polygons": "every external contour pixel (CHAIN_APPROX_NONE), holes filled, x = column"},
              "patches": plist}
    (out / "all_patches_segmentation.json").write_text(json.dumps(master))
    (out / "detections_slide.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    n = {c: sum(1 for i in alive if dets[i]["cls"] == c) for c in CLASS.values()}
    merged = sum(len(dets[i]["merged_from"]) for i in alive)
    (out / "export_summary.md").write_text(
        f"# Export of {res.name} ({now()})\n\nSlide `{args.slide}` ({sw} x {sh}, {args.slide_um_per_px} µm/px); "
        f"{len(plist)} patches; exported {n['crypt']} crypts and {n['gland']} glands (score >= best-F1 thresholds "
        f"{thr}); {merged} duplicate detections from overlapping patches merged (IoU >= {args.merge_iou}).\n"
        f"Master JSON `all_patches_segmentation.json` (schema of the first version), per-detection pixels in `pixels/`, GeoJSON.\n"
        f"Weights sha256 {rc.get('weights_sha256', '')[:12]}; inference input {inp}.\n")
    print(f"exported {n} ({merged} merged) -> {out}")


if __name__ == "__main__":
    main()
