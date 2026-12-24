#!/usr/bin/env python
"""Run a trained src/models/fm model on a folder of image patches (e.g. Visium patches) and save the instances.
The input folder is only read. Output files and their columns are those of yolo/infer.py, so yolo/export_visium.py
works on the result folder unchanged; two files with duplicates removed are added.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/infer_patches.py --run runs/fm/v3/<encoder>/<run folder> --input dataset/inference_dataset/small_intestine/final_patches/A1 \\
        --name hibou_l_frozen_raw_rgb/best/small_intestine_final_patches_A1 [--slide dataset/inference_dataset/small_intestine/A1.jpg] [--device 0]
  $PY src/models/fm/infer_patches.py --run ... --input .../old_patches_A1 --um-per-px 0.1725 --name hibou_l_frozen_raw_rgb/best/small_intestine_old_patches_A1
Layout of every model's Visium results: <model>_<images>/<best|last|averaged>/<patch set>/;
src/benchmark/visium/visium_a1_inference.py starts this script that way and takes the time stamp off the finished folder's name.

Each patch is brought to 0.5 µm/px (area averaging; patches already at 0.5 µm/px are used as they are) and predicted
WHOLE, as the validation photos were: encoder tiles only compute tokens, the head decodes the whole patch. Masks are
mapped back to the patch's own pixels. Pixel size of a patch: its <stem>_coordinates.json (GeneST patch export v3) if
there is one, else --um-per-px. Patch -> slide pixels: patch_coords.txt (1:1 crops) or <stem>_coordinates.json.

Writes results/fm/v3/<name>_<stamp>/:
  STATUS, run.log, run_config.yaml, versions.txt
  predictions.json            COCO-style results per patch (RLE masks in patch pixels), every detection with score >= --keep
  detections.csv              one row per instance at or above the run's validated best-F1 thresholds
                              (eval/<weights>/metrics.json): patch, class, score, bbox and centroid in patch and slide
                              pixels, area in px and µm², touches_patch_border
  detections_slide.geojson    the same instances as polygons in full-resolution slide pixels (QuPath-readable)
  detections_merged.csv, detections_slide_merged.geojson
                              the same after removing duplicates from overlapping patches (slide pixels). Two instances
                              from different patches are one object if they have the same extent (IoU >= 0.5, whatever
                              the class), or if at least half of the smaller one lies in the other and it has the same
                              class or touches its patch border (a copy cut by the patch frame). Kept: among the copies
                              that do not touch their patch border (all copies, if every one does) and are about as
                              large as the largest of them (>= 80 % of its area), the one with the highest score.
                              Instances of ONE patch are never merged with each other (as in the validation scoring)
  overlays/<patch>.jpg        patch with the instances drawn (crypt yellow, gland cyan)
  slide_overview.jpg          with --slide: the slide (about 3,000 px on its long side) with the patch frames and the merged
                              instances; --slide-scale if the patch coordinates are in another frame than that image
  overlays_crypt<a>_gland<b>/ only on request: the overlays at other score thresholds, drawn later from predictions.json:
                              $PY src/models/fm/infer_patches.py --redraw results/fm/v3/<model>/<weights>/<patch set> --thr-crypt 0.5 --thr-gland 0.5
  summary.md                  per patch: size, crypt and gland counts; totals before and after merging; counts at
                              other score thresholds
Other score thresholds for the tables than the validated ones: --thr-crypt / --thr-gland (recorded in run_config.yaml).

A run trained on a normalized image set must see patches normalized the same way. Its input pixels are then read from
the colour-mapped copies that src/preprocessing/visium/normalize_patches.py makes (same file stems, .png):
    dataset/derived/v3/inference/<reinhard_ihc | reinhard_he>/<input path below dataset/inference_dataset>/
  run trained on reinhard_ihc                -> the copies mapped to the IHC reference
  run trained on reinhard_he, reinhard_he_fix -> the copies mapped to the H&E target
  run trained on reinhard_stain (each photo to its own stain's target) -> by the stain of the patches: --stain he
                                                (Visium) reads the H&E-target copies, --stain ihc the IHC-reference ones
Overlays, masks and coordinates stay those of the original patches; run_config.yaml records image_set and pixels_from.
"""
import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from shapely import STRtree
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, data, encoders, stitch, model, engine
from common import Log, code_sha256, data_cfg, hf_env, load_config, now, run_folder, set_status, sha256, stamp, write_versions
from engine import build_model
from genest import evaluation as ge
from yolo.export_visium import read_mapping          # patch -> slide mapping
from yolo.infer import CAT_BGR, IMG_EXT, mask_polygon

CFG = load_config()
CLASS = {1: "Crypt", 2: "Gland"}
QUERY_WARN = 150                                     # Mask2Former has 200 queries: a patch near that count may be saturated
GRID = (0.95, 0.90, 0.85, 0.70, 0.50, 0.30, 0.10)    # score thresholds of the count table in summary.md


COPY = {"reinhard_ihc": "reinhard_ihc", "reinhard_he": "reinhard_he", "reinhard_he_fix": "reinhard_he"}     # image set of the run -> colour target of the copies


def pixel_folder(inp, variant, stain=None):
    """Folder the model's input pixels are read from: the patch folder itself for a run trained on raw RGB, else the
    colour-mapped copies of normalize_patches.py below dataset/derived/v3/inference/ (see the module text)."""
    if variant == "raw":
        return inp
    if variant == "reinhard_stain":
        if stain not in ("he", "ihc"):
            raise SystemExit("the run was trained on photos normalized per stain: say which stain these patches have, --stain he (Visium) or --stain ihc")
        target = "reinhard_he" if stain == "he" else "reinhard_ihc"
    elif variant in COPY:
        target = COPY[variant]
    else:
        raise SystemExit(f"image set {variant!r}: no colour-mapped patch copies are defined for it")
    base = (Path(CFG["paths"]["root"]) / "dataset" / "inference_dataset").resolve()
    rel = inp.relative_to(base) if base in inp.parents else Path(inp.name)
    return Path(data_cfg(CFG)["paths"]["derived"]) / "inference" / target / rel


def patch_um(folder, name, default):
    j = folder / (Path(name).stem + "_coordinates.json")
    if not j.is_file() and folder.name == "Images":                        # the annotated sets keep the coordinates in ../metadata
        j = folder.parent / "metadata" / j.name
    if j.is_file():
        e = json.loads(j.read_text())["export"]
        return float(e.get("output_pixel_size_um") or e["target_pixel_size_um"])
    if default is None:
        raise SystemExit(f"{name}: no _coordinates.json; give --um-per-px")
    return float(default)


def redraw(result_dir, thr_crypt, thr_gland):
    """Overlays of an existing result at other score thresholds, from its predictions.json (CPU only):
    <result>/overlays_crypt<thr>_gland<thr>/<patch>.jpg. The tables and GeoJSON files are not changed."""
    from pycocotools import mask as mask_utils
    res = Path(result_dir).resolve()
    if Path(CFG["paths"]["results"]).resolve() not in res.parents or not (res / "predictions.json").is_file():
        raise SystemExit(f"--redraw must name a result folder (with predictions.json) below {CFG['paths']['results']}")
    inp = Path(yaml.safe_load((res / "run_config.yaml").read_text())["input"])
    thr = {1: thr_crypt, 2: thr_gland}
    by = {}
    for d in json.loads((res / "predictions.json").read_text()):
        if d["score"] >= thr[d["category_id"]]:
            by.setdefault(d["patch"], []).append(d)
    out = res / f"overlays_crypt{thr_crypt:.2f}_gland{thr_gland:.2f}"
    out.mkdir(exist_ok=True)
    total = {1: 0, 2: 0}
    for f in sorted(p for p in inp.iterdir() if p.suffix.lower() in IMG_EXT):
        bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        sc = min(1.0, 2000 / max(h, w))
        ov = cv2.resize(bgr, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
        n = {1: 0, 2: 0}
        for d in by.get(f.name, []):
            x, y, bw, bh = (int(v) for v in d["bbox"])
            m = mask_utils.decode({"size": d["segmentation"]["size"], "counts": d["segmentation"]["counts"].encode()})[y:y + bh, x:x + bw]
            poly = mask_polygon(m)
            if poly is not None:
                cv2.polylines(ov, [np.round((poly + [x, y]) * sc).astype(np.int32)], True, CAT_BGR[d["category_id"]], 2, cv2.LINE_AA)
                n[d["category_id"]] += 1
        label = f"{f.stem[:44]}: {n[1]} crypts (>= {thr_crypt}), {n[2]} glands (>= {thr_gland})"
        (tw, th), b = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(ov, (0, 0), (tw + 10, th + b + 10), (0, 0, 0), -1)
        cv2.putText(ov, label, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{f.stem}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
        total[1] += n[1]
        total[2] += n[2]
    print(f"{out}: {total[1]} crypts, {total[2]} glands drawn (per patch, duplicates not removed)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redraw", help="existing result folder: only draw its overlays again at --thr-crypt / --thr-gland (CPU)")
    ap.add_argument("--thr-crypt", type=float, help="score threshold for crypts in the tables (default: the run's validated best-F1 threshold)")
    ap.add_argument("--thr-gland", type=float, help="the same for glands")
    ap.add_argument("--run", help="trained run folder runs/fm/v3/<encoder>/<run>")
    ap.add_argument("--weights", default="best", help="a scored weights file of the run: best, last (the final epoch), epoch_XXX, or the file with the "
                    "saved checkpoints averaged, avg_epoch<a>-<b>")
    ap.add_argument("--input", help="folder of patches (read only)")
    ap.add_argument("--um-per-px", type=float, help="µm per pixel of patches that have no _coordinates.json")
    ap.add_argument("--slide", help="slide image for slide_overview.jpg (read only)")
    ap.add_argument("--slide-scale", type=float, default=1.0, help="pixels of the --slide image per pixel of the frame the patch coordinates are in: 1 if "
                    "the patches were cut from that image; e.g. 0.2835 for a Space Ranger hires image of a slide whose full-resolution image is not on disk")
    ap.add_argument("--stain", choices=("he", "ihc"), help="stain of the patches; needed only for a run trained on photos normalized per stain (reinhard_stain)")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", help="output folder below results/fm/v3 (a time stamp is added): <model>_<images>/<weights>/<patch set>")
    ap.add_argument("--keep", type=float, default=0.05, help="lowest score saved in predictions.json")
    ap.add_argument("--max-det", type=int, default=300)
    a = ap.parse_args()
    if a.redraw:
        if a.thr_crypt is None or a.thr_gland is None:
            ap.error("--redraw needs --thr-crypt and --thr-gland")
        return redraw(a.redraw, a.thr_crypt, a.thr_gland)
    if not (a.run and a.input and a.name):
        ap.error("--run, --input and --name are required")
    hf_env(CFG)
    run = run_folder(CFG, a.run)
    rc = yaml.safe_load((run / "run_config.yaml").read_text())
    s = rc["settings"]
    variant = s.get("variant", "raw")
    wfile = run / "weights" / f"{a.weights}.pt"
    mfile = run / "eval" / a.weights / "metrics.json"
    all_photos = bool((rc.get("data") or {}).get("validation_photos_in_training")) and a.thr_crypt is not None and a.thr_gland is not None
    if not wfile.is_file() or not (mfile.is_file() or all_photos):         # the score thresholds of the tables come from the scoring of that file
        have = sorted(p.parent.name for p in (run / "eval").glob("*/metrics.json"))
        raise SystemExit(f"{run.name}: weights '{a.weights}' are not there or were not scored. Scored files: {', '.join(have)}"
                         + ("" if mfile.is_file() else ". A run on all photos (train.py --train-all) has no validation: give --thr-crypt and --thr-gland"))
    validated = json.loads(mfile.read_text())["best_f1_threshold"] if mfile.is_file() else {"Crypt": None, "Gland": None}
    thr = {"Crypt": float(validated["Crypt"] if a.thr_crypt is None else a.thr_crypt), "Gland": float(validated["Gland"] if a.thr_gland is None else a.thr_gland)}
    by_hand = any(validated[k] is None or abs(thr[k] - float(validated[k])) > 1e-9 for k in thr)
    if min(thr.values()) < a.keep:
        ap.error(f"thresholds below --keep ({a.keep}) cannot be applied: lower --keep")
    inp = Path(a.input).resolve()
    files = sorted(p for p in inp.iterdir() if p.suffix.lower() in IMG_EXT)
    pix = pixel_folder(inp, variant, a.stain)                               # where the model's input pixels come from
    if pix != inp:
        missing = [f.name for f in files if not (pix / (f.stem + ".png")).is_file()]
        if missing:
            raise SystemExit(f"{run.name} was trained on the image set {variant}: its input must be colour-mapped the same way, and "
                             f"{len(missing)} of {len(files)} copies are missing in {pix}. Make them (CPU, env spatial):\n"
                             f"  python src/preprocessing/visium/normalize_patches.py --input {inp} --um-per-px <µm per pixel of the patches>")
    mapping = read_mapping(inp)
    out = Path(CFG["paths"]["results"]) / f"{a.name}_{stamp()}"
    (out / "overlays").mkdir(parents=True)
    log = Log(out / "run.log")
    set_status(out, "RUNNING")
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    (out / "run_config.yaml").write_text(yaml.safe_dump({
        "task": "inference", "started": now(), "command": " ".join(sys.argv), "model_run": str(run), "model": rc["model"], "exp": rc["model"],
        "weights": str(wfile), "weights_sha256": sha256(wfile), "input": str(inp), "n_patches": len(files), "um_per_px": a.um_per_px,
        "image_set": variant, "pixels_from": str(pix),
        "input_mode": "whole patch at 0.5 µm/px (area averaging when the patch is finer, bicubic when it is coarser)", "slide": a.slide, "slide_scale": a.slide_scale,
        "thresholds_best_f1": thr, "thresholds_validated": validated, "thresholds_set_by_hand": by_hand,
        "thresholds_note": "thresholds_best_f1 = the thresholds applied in the tables (key name as yolo.export_visium reads it)", "keep_score": a.keep, "max_det": a.max_det, "device": a.device,
        "code_sha256": code_sha256()}, sort_keys=False, allow_unicode=True))
    write_versions(out / "versions.txt")
    try:
        ck = torch.load(wfile, map_location="cpu", weights_only=False)
        model = build_model(CFG, s).to(device).eval()
        model.load_trainable(ck["ema"] if a.weights == "last" else ck["model"])
        thr_text = (f"crypt >= {thr['Crypt']}, gland >= {thr['Gland']}"
                    + (f" (set by hand; validated: crypt {validated['Crypt']}, gland {validated['Gland']})" if by_hand else " (the run's validated best-F1 thresholds)"))
        which = f"epoch {ck['epoch'] + 1}" if ck.get("epoch") is not None else f"the weights of {len(ck.get('averaged_from') or [])} saved epoch files averaged"
        log(f"{rc['model']} {a.weights}.pt ({which}) on {len(files)} patches from {inp}"
            + (f", pixels from {pix} (image set {variant})" if pix != inp else "") + f"; thresholds {thr_text}")
        results, rows, feats, summary, inst = [], [], [], [], []
        for f in files:
            t0 = time.perf_counter()
            bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)
            h, w = bgr.shape[:2]
            src = bgr                                                        # what the model sees; bgr is what the overlays show
            if pix != inp:
                src = cv2.imread(str(pix / (f.stem + ".png")), cv2.IMREAD_COLOR)
                if src is None or src.shape[:2] != (h, w):
                    raise RuntimeError(f"{pix / (f.stem + '.png')}: missing or not {w} x {h} px as {f.name}")
            um = patch_um(inp, f.name, a.um_per_px)
            fct = um / 0.5                                                   # patch pixel -> 0.5 µm/px pixel
            if abs(fct - 1) < 0.005:
                fct, small = 1.0, src
            else:
                small = cv2.resize(src, (max(1, round(w * fct)), max(1, round(h * fct))), interpolation=cv2.INTER_AREA if fct < 1 else cv2.INTER_CUBIC)   # as genest.scale.resample: area averaging down, bicubic up
            h5, w5 = small.shape[:2]
            fx, fy = w5 / w, h5 / h                                          # realized factors
            img = torch.from_numpy(np.ascontiguousarray(small[..., ::-1])).permute(2, 0, 1).to(device)
            dets = model.finish(model.predict_raw(img, min_score=a.keep, max_det=a.max_det), a.keep)
            x0, y0, sx, sy = mapping.get(f.name, (0.0, 0.0, 1.0, 1.0))       # patch pixel -> slide pixel
            n = {1: 0, 2: 0}
            sc = min(1.0, 2000 / max(h, w))
            ov = cv2.resize(bgr, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
            k = -1
            for d in sorted(dets, key=lambda d: -d["score"]):
                cat, m5 = d["label"] + 1, d["mask"]
                mh, mw = m5.shape
                if fct == 1.0:
                    m, px, py = m5, d["x1"], d["y1"]
                else:                                                        # the 0.5 µm/px crop in the patch's own pixels
                    px, py = int(np.floor(d["x1"] / fx)), int(np.floor(d["y1"] / fy))
                    qx, qy = min(w, int(np.ceil((d["x1"] + mw) / fx))), min(h, int(np.ceil((d["y1"] + mh) / fy)))
                    m = cv2.resize(m5.astype(np.uint8) * 255, (max(1, qx - px), max(1, qy - py)), interpolation=cv2.INTER_LINEAR) > 127
                rle = ge.rle_from_crop(m, px, py, h, w)
                if rle is None:
                    continue
                k += 1                                                       # index among the patch's saved detections = its id
                ys, xs = np.nonzero(m)
                bx, by, bw, bh = px + int(xs.min()), py + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
                results.append({"patch": f.name, "category_id": cat, "score": float(d["score"]), "segmentation": rle, "bbox": [bx, by, bw, bh]})
                name = CLASS[cat]
                if d["score"] < thr[name]:
                    continue
                n[cat] += 1
                area = int(m.sum())
                cx, cy = px + float(xs.mean()), py + float(ys.mean())
                poly = mask_polygon(m)
                touch = bool(d["x1"] <= 1 or d["y1"] <= 1 or d["x1"] + mw >= w5 - 1 or d["y1"] + mh >= h5 - 1)
                iid = f"{f.stem}_{k:04d}"
                row = {"patch": f.name, "id": iid, "class": name, "score": round(float(d["score"]), 4), "bbox_x": bx, "bbox_y": by, "bbox_w": bw, "bbox_h": bh,
                       "centroid_x": round(cx, 1), "centroid_y": round(cy, 1), "slide_centroid_x": round(x0 + cx * sx, 1), "slide_centroid_y": round(y0 + cy * sy, 1),
                       "area_px": area, "area_um2": round(area * um * um, 1), "touches_patch_border": int(touch)}
                rows.append(row)
                ring = feat = None
                if poly is not None:
                    poly = poly + [px, py]
                    cv2.polylines(ov, [np.round(poly * sc).astype(np.int32)], True, CAT_BGR[cat], 2, cv2.LINE_AA)
                    ring = (poly * [sx, sy] + [x0, y0]).round(1).tolist()
                    feat = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + [ring[0]]]},
                            "properties": {"objectType": "detection", "id": iid, "classification": {"name": name}, "score": float(d["score"]),
                                           "patch": f.name, "area_um2": row["area_um2"]}}
                    feats.append(feat)
                inst.append({"row": row, "feat": feat, "ring": ring})        # ring None: a mask too small for an outline (kept, never merged)
            label = f"{f.stem[:44]}: {n[1]} crypts (>= {thr['Crypt']}), {n[2]} glands (>= {thr['Gland']})"
            (tw, th), b = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(ov, (0, 0), (tw + 10, th + b + 10), (0, 0, 0), -1)
            cv2.putText(ov, label, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out / "overlays" / f"{f.stem}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
            dt = time.perf_counter() - t0
            summary.append((f.name, w, h, um, w5, h5, n[1], n[2], k + 1, dt))
            log(f"  {f.name}: {w}x{h} px at {um:.4g} µm/px -> {w5}x{h5} px at 0.5 µm/px; {n[1]} crypts, {n[2]} glands above threshold, {k + 1} detections saved, {dt:.1f} s"
                + ("  (many objects: near the model's limit of 200 per patch)" if n[1] + n[2] >= QUERY_WARN else ""))

        # ---- duplicates from overlapping patches (slide pixels)
        polys = []
        for it in inst:
            p = Polygon(it["ring"]) if it["ring"] else Polygon()
            polys.append(p if p.is_valid else p.buffer(0))
        parent = list(range(len(inst)))

        def same_object(i, j):
            a_, b_ = polys[i], polys[j]
            inter = a_.intersection(b_).area
            if inter <= 0:
                return False
            if inter >= 0.5 * (a_.area + b_.area - inter):                    # same extent (IoU >= 0.5), whatever the class
                return True
            small = i if a_.area <= b_.area else j                           # a part of the other: same class, or cut by its patch frame
            return inter >= 0.5 * polys[small].area and (inst[i]["row"]["class"] == inst[j]["row"]["class"] or bool(inst[small]["row"]["touches_patch_border"]))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        if polys:
            tree = STRtree(polys)
            for i, p in enumerate(polys):
                for j in tree.query(p):
                    j = int(j)
                    if j <= i or inst[i]["row"]["patch"] == inst[j]["row"]["patch"] or p.is_empty or polys[j].is_empty:
                        continue
                    if same_object(i, j):
                        parent[find(i)] = find(j)
        groups = {}
        for i in range(len(inst)):
            groups.setdefault(find(i), []).append(i)
        merged_rows, merged_feats = [], []
        for g in groups.values():
            cand = [i for i in g if not inst[i]["row"]["touches_patch_border"]] or g
            amax = max(polys[i].area for i in cand)
            keep = max((i for i in cand if polys[i].area >= 0.8 * amax), key=lambda i: inst[i]["row"]["score"])
            r = dict(inst[keep]["row"])
            r["duplicates_removed"] = ";".join(inst[i]["row"]["id"] for i in g if i != keep)
            merged_rows.append(r)
            if inst[keep]["feat"] is not None:
                merged_feats.append(inst[keep]["feat"])
        merged_rows.sort(key=lambda r: r["id"])

        (out / "predictions.json").write_text(json.dumps(results))
        for name, rr in (("detections.csv", rows), ("detections_merged.csv", merged_rows)):
            with open(out / name, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rr[0].keys()) if rr else ["patch"])
                wr.writeheader()
                wr.writerows(rr)
        (out / "detections_slide.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        (out / "detections_slide_merged.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": merged_feats}))

        if a.slide:                                                      # slide, about 3,000 px on its long side, with patch frames and merged instances
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None
            with Image.open(a.slide) as im:
                W, H = im.size
                ds = max(1, round(max(W, H) / 3000))
                if ds > 1:
                    im.draft("RGB", (W // max(1, ds // 2), H // max(1, ds // 2)))       # JPEG: decode small
                small = np.asarray(im.convert("RGB").resize((W // ds, H // ds), Image.BILINEAR))[..., ::-1].copy()
            k = small.shape[1] / W * a.slide_scale                       # patch-coordinate frame -> overview pixels
            for n_, bw_, bh_, *_ in summary:
                x0, y0, sx, sy = mapping.get(n_, (0.0, 0.0, 1.0, 1.0))
                cv2.rectangle(small, (round(x0 * k), round(y0 * k)), (round((x0 + bw_ * sx) * k), round((y0 + bh_ * sy) * k)), (60, 60, 60), 2)
            for ft in merged_feats:
                ring = np.round(np.asarray(ft["geometry"]["coordinates"][0]) * k).astype(np.int32)
                cv2.polylines(small, [ring], True, CAT_BGR[1 if ft["properties"]["classification"]["name"] == "Crypt" else 2], 2, cv2.LINE_AA)
            cv2.imwrite(str(out / "slide_overview.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 90])

        nb = {c: sum(r["class"] == c for r in rows) for c in CLASS.values()}
        na = {c: sum(r["class"] == c for r in merged_rows) for c in CLASS.values()}
        md = [f"# {rc['model']} {a.weights}.pt on {inp.parent.name}/{inp.name}", "",
              f"Model run `{run}` ({which}); image set {variant}" + (f" (the model read the colour-mapped copies in `{pix}`)" if pix != inp else "")
              + f"; every patch predicted whole at 0.5 µm/px; instances counted at the score thresholds {thr_text}.", "",
              "| patch | size (px) | µm/px | size at 0.5 µm/px | crypts | glands | detections saved | s |", "|---|---|---|---|---|---|---|---|"]
        md += [f"| {n_} | {w}x{h} | {um:.4g} | {w5}x{h5} | {c1} | {c2} | {nd} | {t:.1f} |" for n_, w, h, um, w5, h5, c1, c2, nd, t in summary]
        md += [f"| **total, per patch** | | | | **{nb['Crypt']}** | **{nb['Gland']}** | | |",
               f"| **total, duplicates from overlapping patches removed** | | | | **{na['Crypt']}** | **{na['Gland']}** | | |", "",
               f"- Instances that touch their patch border (possibly cut): {sum(r['touches_patch_border'] for r in merged_rows)} of {len(merged_rows)} after merging.",
               f"- Largest number of instances in one patch: {max((r[6] + r[7] for r in summary), default=0)} (the model can output at most 200 per patch).", "",
               "Instances per patch at other score thresholds (duplicates not removed; every detection with score >= "
               f"{a.keep} is in `predictions.json`):", "",
               "| score threshold | " + " | ".join(f"{t:.2f}" for t in GRID) + " |", "|---|" + "---|" * len(GRID)]
        md += [f"| {CLASS[c].lower()}s | " + " | ".join(str(sum(r["category_id"] == c and r["score"] >= t for r in results)) for t in GRID) + " |" for c in CLASS]
        (out / "summary.md").write_text("\n".join(md) + "\n")
        set_status(out, "DONE")
        log(f"done: {len(rows)} instances above threshold ({nb['Crypt']} crypts, {nb['Gland']} glands); {len(merged_rows)} after removing duplicates "
            f"({na['Crypt']} crypts, {na['Gland']} glands) -> {out}")
        print(out)
    except BaseException:
        log("FAILED\n" + traceback.format_exc())
        set_status(out, "FAILED")
        raise


if __name__ == "__main__":
    main()
