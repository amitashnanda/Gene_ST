"""Run a trained whole-photo model (src/models/maskrcnn, src/models/mask2former, src/models/unet) on a folder of image patches (e.g. Visium
patches) and save the instances. Started through a model folder's own infer_patches.py:

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  PYTHONPATH=src:src/models $PY -m mask2former.infer_patches --run runs/mask2former/v3/<run> --weights avg_epoch020-070 \\
        --input dataset/inference_dataset/small_intestine/final_patches/A1 --name swin_t_s0_avg_A1_final_patches \\
        [--slide dataset/inference_dataset/small_intestine/A1.jpg] [--um-per-px 0.1725] [--device 0]

The input folder is only read. The files written, their columns and the rule for duplicates are those of
src/models/fm/infer_patches.py (the foundation model) and of yolo/infer.py, so the results of all models can be laid side
by side and yolo/export_visium.py works on a result folder unchanged.

Each patch is brought to 0.5 µm/px (area averaging; bicubic when the patch is coarser; patches already at 0.5 µm/px
are used as they are) and predicted WHOLE, as the validation photos were: the model makes its working image at
1.0 µm/px from it (2 x 2 mean). Masks are mapped back to the patch's own pixels. Pixel size of a patch: its
<stem>_coordinates.json (GeneST patch export v3) if there is one, else --um-per-px. Patch -> slide pixels:
patch_coords.txt (1:1 crops) or <stem>_coordinates.json.

COLOUR. A run trained on the image set reinhard_ihc must see patches that are colour-mapped the same way. Their
pixels are then read from the copy that src/preprocessing/visium/normalize_patches.py makes (source statistics pooled over
the tissue of all patches of the folder = one slide; target = the IHC reference of protocol v3):
    dataset/derived/v3/inference/reinhard_ihc/<input path below dataset/inference_dataset>/<stem>.png
The ORIGINAL patches still give the size, the pixel size, the slide position and the pictures: the overlays show the
original colours. If the copy is missing, the script stops and prints the command that makes it. A run trained on raw
RGB reads the patches as they are.

Writes results/<model>/v3/<name>_<stamp>/:
  STATUS, run.log, run_config.yaml, versions.txt
  predictions.json            COCO-style results per patch (RLE masks in patch pixels), every detection with score >= --keep
  detections.csv              one row per instance at or above the validated best-F1 thresholds of the weights file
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
  overlays/<patch>.jpg        the original patch with the instances drawn (crypt yellow, gland cyan)
  slide_overview.jpg          with --slide: the slide (about 3,000 px on its long side) with the patch frames and the merged
                              instances; --slide-scale if the patch coordinates are in another frame than that image
  overlays_crypt<a>_gland<b>/ only on request: the overlays at other score thresholds, drawn later from predictions.json:
                              ... -m <model>.infer_patches --redraw results/<model>/v3/<result> --thr-crypt 0.5 --thr-gland 0.5
  overlays_model_input/       only on request: the same instances drawn on the pixels the model saw (the colour-mapped
                              copies), to look at what the model was given:
                              ... -m <model>.infer_patches --redraw results/<model>/v3/<result> --model-input
  summary.md                  per patch: size, crypt and gland counts; totals before and after merging; counts at
                              other score thresholds
Other score thresholds for the tables than the validated ones: --thr-crypt / --thr-gland (recorded in run_config.yaml).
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

from genest import evaluation as ge

from .common import Log, code_sha256, data_cfg, now, set_status, sha256, stamp, write_versions
from .evaluate import load_weights

CLASS = {1: "Crypt", 2: "Gland"}
GRID = (0.95, 0.90, 0.85, 0.70, 0.50, 0.30, 0.10)    # score thresholds of the count table in summary.md
COPY = {"reinhard_ihc": "reinhard_ihc"}             # image set of a run -> folder of normalize_patches.py's copies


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


def pixel_folder(cfg, inp, variant):
    """Where the pixels a run must see are read: the input folder itself for a raw-RGB run, else the colour-mapped
    copy of normalize_patches.py below dataset/derived/v3/inference/."""
    if variant == "raw":
        return inp
    if variant not in COPY:
        raise SystemExit(f"image set {variant!r}: no colour-mapped patch copies are defined for it")
    base = (Path(cfg["paths"]["root"]) / "dataset" / "inference_dataset").resolve()
    rel = inp.relative_to(base) if base in inp.parents else Path(inp.name)
    return Path(data_cfg(cfg)["paths"]["derived"]) / "inference" / COPY[variant] / rel


def redraw(cfg, result_dir, thr_crypt=None, thr_gland=None, model_input=False):
    """Overlays of an existing result drawn again from its predictions.json (CPU only; the tables and GeoJSON files
    are not changed):
      at other score thresholds          -> <result>/overlays_crypt<thr>_gland<thr>/<patch>.jpg
      model_input: on the pixels the model saw (the colour-mapped copies) instead of the original patches
                                         -> <result>/overlays_model_input[_crypt<thr>_gland<thr>]/<patch>.jpg
    Thresholds not given: those the result was made with."""
    from pycocotools import mask as mask_utils
    from yolo.infer import CAT_BGR, IMG_EXT, mask_polygon
    res = Path(result_dir).resolve()
    if not (res / "predictions.json").is_file():
        raise SystemExit(f"{res}: no predictions.json")
    rcfg = yaml.safe_load((res / "run_config.yaml").read_text())
    inp = Path(rcfg["input"])
    pix = Path(rcfg.get("pixels_from") or inp)
    own = thr_crypt is None and thr_gland is None
    thr_crypt = float(rcfg["thresholds_best_f1"]["Crypt"] if thr_crypt is None else thr_crypt)
    thr_gland = float(rcfg["thresholds_best_f1"]["Gland"] if thr_gland is None else thr_gland)
    if own and not model_input:
        raise SystemExit("--redraw needs --thr-crypt / --thr-gland or --model-input (the overlays at the result's own thresholds exist)")
    thr = {1: thr_crypt, 2: thr_gland}
    by = {}
    for d in json.loads((res / "predictions.json").read_text()):
        if d["score"] >= thr[d["category_id"]]:
            by.setdefault(d["patch"], []).append(d)
    out = res / (("overlays_model_input" if model_input else "overlays") + ("" if own else f"_crypt{thr_crypt:.2f}_gland{thr_gland:.2f}"))
    out.mkdir(exist_ok=True)
    total = {1: 0, 2: 0}
    for f in sorted(p for p in inp.iterdir() if p.suffix.lower() in IMG_EXT):
        bgr = cv2.imread(str(pix / (f.stem + ".png") if model_input and pix != inp else f), cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"{pix / (f.stem + '.png')}: the copy the model read is not there any more")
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
        label = (f"{f.stem[:44]}: {n[1]} crypts (>= {thr_crypt}), {n[2]} glands (>= {thr_gland})"
                 + (f"; colours as the model saw them ({rcfg.get('image_set')})" if model_input and pix != inp else ""))
        (tw, th), b = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(ov, (0, 0), (tw + 10, th + b + 10), (0, 0, 0), -1)
        cv2.putText(ov, label, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{f.stem}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
        total[1] += n[1]
        total[2] += n[2]
    print(f"{out}: {total[1]} crypts, {total[2]} glands drawn (per patch, duplicates not removed)")


def merge_duplicates(inst):
    """inst: [{'row': table row, 'feat': GeoJSON feature or None, 'ring': slide-pixel outline or None}] of every patch.
    -> (rows, features) with the duplicates from overlapping patches removed (rule: the module's text)."""
    from shapely import STRtree
    from shapely.geometry import Polygon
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
    rows, feats = [], []
    for g in groups.values():
        cand = [i for i in g if not inst[i]["row"]["touches_patch_border"]] or g
        amax = max(polys[i].area for i in cand)
        keep = max((i for i in cand if polys[i].area >= 0.8 * amax), key=lambda i: inst[i]["row"]["score"])
        r = dict(inst[keep]["row"])
        r["duplicates_removed"] = ";".join(inst[i]["row"]["id"] for i in g if i != keep)
        rows.append(r)
        if inst[keep]["feat"] is not None:
            feats.append(inst[keep]["feat"])
    rows.sort(key=lambda r: r["id"])
    return rows, feats


def main(spec, doc=None):
    cfg = spec.cfg
    ap = argparse.ArgumentParser(description=(doc or "") + "\n\n" + __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--redraw", help="existing result folder: only draw its overlays again at --thr-crypt / --thr-gland and / or with --model-input (CPU)")
    ap.add_argument("--model-input", action="store_true", help="with --redraw: draw on the pixels the model saw (the colour-mapped copies) instead of "
                    "the original patches -> <result>/overlays_model_input/")
    ap.add_argument("--thr-crypt", type=float, help="score threshold for crypts in the tables (default: the validated best-F1 threshold of the weights file)")
    ap.add_argument("--thr-gland", type=float, help="the same for glands")
    ap.add_argument("--run", help=f"trained run folder below {cfg['paths']['runs']}")
    ap.add_argument("--weights", default="best", help="weights file of the run without .pt: best, last, epoch_XXX or avg_epoch<a>-<b> (it must be scored: eval/<weights>/)")
    ap.add_argument("--input", help="folder of patches of ONE slide (read only)")
    ap.add_argument("--um-per-px", type=float, help="µm per pixel of patches that have no _coordinates.json")
    ap.add_argument("--slide", help="slide image for slide_overview.jpg (read only)")
    ap.add_argument("--slide-scale", type=float, default=1.0, help="pixels of the --slide image per pixel of the frame the patch coordinates are in: 1 if "
                    "the patches were cut from that image; e.g. 0.2835 for a Space Ranger hires image of a slide whose full-resolution image is not on disk")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", help="output folder name (a time stamp is added)")
    ap.add_argument("--keep", type=float, default=0.05, help="lowest score saved in predictions.json")
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--out-root", help="write below this folder instead of the model's results folder (checks)")
    a = ap.parse_args()
    if a.redraw:
        return redraw(cfg, a.redraw, a.thr_crypt, a.thr_gland, a.model_input)
    if not (a.run and a.input and a.name):
        ap.error("--run, --input and --name are required")
    from yolo.export_visium import read_mapping          # patch -> slide mapping
    from yolo.infer import CAT_BGR, IMG_EXT, mask_polygon
    run = Path(a.run).resolve()
    if run.parent != Path(cfg["paths"]["runs"]).resolve():
        raise SystemExit(f"--run must name a run folder directly below {cfg['paths']['runs']}")
    rc = yaml.safe_load((run / "run_config.yaml").read_text())
    s = rc["settings"]
    variant = s.get("variant", "raw")
    wfile = run / "weights" / f"{a.weights}.pt"
    mfile = run / "eval" / a.weights / "metrics.json"
    if not wfile.is_file() or not mfile.is_file():
        raise SystemExit(f"{run.name}: weights/{a.weights}.pt or its scoring (eval/{a.weights}/metrics.json) is missing; the score thresholds come from "
                         f"that scoring (python -m {spec.module('evaluate')} --run {run} --weights {a.weights})")
    validated = json.loads(mfile.read_text())["best_f1_threshold"]
    thr = {"Crypt": float(validated["Crypt"] if a.thr_crypt is None else a.thr_crypt), "Gland": float(validated["Gland"] if a.thr_gland is None else a.thr_gland)}
    by_hand = any(abs(thr[k] - float(validated[k])) > 1e-9 for k in thr)
    if min(thr.values()) < a.keep:
        ap.error(f"thresholds below --keep ({a.keep}) cannot be applied: lower --keep")
    inp = Path(a.input).resolve()
    files = sorted(p for p in inp.iterdir() if p.suffix.lower() in IMG_EXT)
    if not files:
        raise SystemExit(f"no images in {inp}")
    pix = pixel_folder(cfg, inp, variant)
    norm = None
    if variant != "raw":
        missing = [f.name for f in files if not (pix / (f.stem + ".png")).is_file()]
        um0 = a.um_per_px if a.um_per_px is not None else patch_um(inp, files[0].name, None)
        if missing:
            raise SystemExit(f"{run.name} was trained on the image set {variant}: its patches must be colour-mapped the same way first, and "
                             f"{len(missing)} of {len(files)} copies are missing in {pix}. Make them (CPU, env spatial):\n"
                             f"  cd {cfg['paths']['root']} && {cfg['envs']['python']} src/preprocessing/visium/normalize_patches.py "
                             f"--input {inp} --um-per-px {um0}")
        sj = pix / "stats.json"
        norm = json.loads(sj.read_text()) if sj.is_file() else {}
        if norm.get("input") and Path(norm["input"]).resolve() != inp:
            raise SystemExit(f"{sj}: these copies were made from {norm['input']}, not from {inp}")
    mapping = read_mapping(inp)
    out = Path(a.out_root or cfg["paths"]["results"]) / f"{a.name}_{stamp()}"
    (out / "overlays").mkdir(parents=True)
    log = Log(out / "run.log")
    set_status(out, "RUNNING")
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    queries = (s.get("model") or {}).get("queries")
    (out / "run_config.yaml").write_text(yaml.safe_dump({
        "task": "inference", "started": now(), "command": " ".join(sys.argv), "model_run": str(run), "model": rc["model"], "exp": rc["model"],
        "weights": str(wfile), "weights_sha256": sha256(wfile), "input": str(inp), "n_patches": len(files), "um_per_px": a.um_per_px,
        "image_set": variant, "pixels_from": str(pix),
        "colour_mapping": None if norm is None else {"script": "src/preprocessing/visium/normalize_patches.py", "stats": str(pix / "stats.json"),
                                                     "um_per_px": norm.get("um_per_px"), "pooling": norm.get("pooling"),
                                                     "source_mu": norm.get("source_mu"), "source_sd": norm.get("source_sd")},
        "input_mode": "whole patch at 0.5 µm/px (area averaging when the patch is finer, bicubic when it is coarser); the model's working image is "
                      "1.0 µm/px (2 x 2 mean)", "slide": a.slide, "slide_scale": a.slide_scale,
        "thresholds_best_f1": thr, "thresholds_validated": validated, "thresholds_set_by_hand": by_hand,
        "thresholds_note": "thresholds_best_f1 = the thresholds applied in the tables (key name as yolo.export_visium reads it)", "keep_score": a.keep, "max_det": a.max_det, "device": a.device,
        "code_sha256": code_sha256(cfg)}, sort_keys=False, allow_unicode=True))
    write_versions(out / "versions.txt", [a.device])
    try:
        model = spec.build(cfg, s).to(device).eval()
        epoch = load_weights(model, run, a.weights)
        which = f"epoch {epoch}" if epoch is not None else "the mean of the saved epoch files"
        thr_text = (f"crypt >= {thr['Crypt']}, gland >= {thr['Gland']}"
                    + (f" (set by hand; validated: crypt {validated['Crypt']}, gland {validated['Gland']})" if by_hand else f" (the validated best-F1 thresholds of {a.weights}.pt)"))
        log(f"{rc['model']} {a.weights}.pt ({which}) on {len(files)} patches from {inp}; image set {variant}"
            + (f", pixels from {pix}" if variant != "raw" else "") + f"; thresholds {thr_text}")
        results, rows, feats, summary, inst = [], [], [], [], []
        for f in files:
            t0 = time.perf_counter()
            bgr = cv2.imread(str(f), cv2.IMREAD_COLOR)                       # the original patch: size, pictures
            h, w = bgr.shape[:2]
            if variant == "raw":
                src = bgr
            else:
                src = cv2.imread(str(pix / (f.stem + ".png")), cv2.IMREAD_COLOR)   # what the model sees
                if src is None or src.shape[:2] != (h, w):
                    raise RuntimeError(f"{pix / (f.stem + '.png')}: missing or not {w} x {h} px as {f.name}")
            um = patch_um(inp, f.name, a.um_per_px)
            if norm and norm.get("um_per_px") and abs(float(norm["um_per_px"]) - um) > 0.005 * um:
                raise RuntimeError(f"{f.name}: {um} µm/px here, but the colour-mapped copies were made with {norm['um_per_px']} µm/px")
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
                + (f"  (many objects: near the model's limit of {queries} per patch)" if queries and n[1] + n[2] >= 0.75 * queries else ""))

        merged_rows, merged_feats = merge_duplicates(inst)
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
              f"Model run `{run}` ({which}); image set {variant}" + (f" (pixels from `{pix}`)" if variant != "raw" else "") + "; every patch predicted "
              f"whole from its 0.5 µm/px copy (working image 1.0 µm/px); instances counted at the score thresholds {thr_text}.", "",
              "| patch | size (px) | µm/px | size at 0.5 µm/px | crypts | glands | detections saved | s |", "|---|---|---|---|---|---|---|---|"]
        md += [f"| {n_} | {w}x{h} | {um:.4g} | {w5}x{h5} | {c1} | {c2} | {nd} | {t:.1f} |" for n_, w, h, um, w5, h5, c1, c2, nd, t in summary]
        md += [f"| **total, per patch** | | | | **{nb['Crypt']}** | **{nb['Gland']}** | | |",
               f"| **total, duplicates from overlapping patches removed** | | | | **{na['Crypt']}** | **{na['Gland']}** | | |", "",
               f"- Instances that touch their patch border (possibly cut): {sum(r['touches_patch_border'] for r in merged_rows)} of {len(merged_rows)} after merging.",
               f"- Largest number of instances in one patch: {max((r[6] + r[7] for r in summary), default=0)}"
               + (f" (the model can output at most {queries} per patch)." if queries else "."), "",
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
