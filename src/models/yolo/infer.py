#!/usr/bin/env python
"""Run a trained YOLO run on a folder of image patches (e.g. Visium patches) and save the instances.

  cd Gene_ST; PYTHONNOUSERSITE=1 PYTHONPATH=src:src/models python -m yolo.infer --run runs/yolo/v3/P00_s0_<stamp>
      --input dataset/inference_dataset/small_intestine/old_patches/old_patches_A1 --um-per-px 0.1721 [--weights best]
      [--device 0] [--name P0_infer_old_patches_A1]          (env bench_yolo26)

The input follows how the run was trained (as yolo/evaluate.py):
* P0 (trainer 'ultralytics'): the patch as it is, long side resized to imgsz (1024) as in training; the physical scale
  the model sees is then um_per_px x long side / 1024 (reported per patch).
* P1-P3 (trainer 'genest'): the patch resampled to 0.5 µm/px first (needs --um-per-px), then whole, glass padded to
  the training canvas grid.
Masks and boxes are mapped back to the patch's own pixels; with <input>/patch_coords.txt (patch_name xmin ymin ...,
full-resolution slide pixels, patches cut 1:1) they are also given in slide pixels.
Writes <paths.yolo_results>/<name>_<stamp>/ = results/yolo/v3/... (training runs in runs/yolo/v3/):
  STATUS, run.log, run_config.yaml, versions.txt,
  predictions.json   COCO-style results per patch (RLE masks in patch pixels), every detection with score >= --keep
  detections.csv     one row per instance at or above the run's validated best-F1 thresholds (eval/<weights>/metrics.json):
                     patch, class, score, bbox and centroid in patch and slide pixels, area in px and µm²
  detections_slide.geojson   the same instances as polygons in full-resolution slide pixels (QuPath-readable)
  overlays/<patch>.jpg       patch with the instances drawn (crypt yellow, gland cyan)
  summary.md          per patch: size, scale seen by the model, crypt and gland counts
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

SRC = Path(__file__).resolve().parents[2]
ROOT = SRC.parent
for p in (SRC, SRC / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from genest.config import load_config  # noqa: E402
from genest.runs import RunLog, code_fingerprint, now, set_status, sha256, stamp, write_versions  # noqa: E402

CLASS = {1: "Crypt", 2: "Gland"}
CAT_BGR = {1: (0, 230, 255), 2: (255, 255, 0)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def read_coords(folder):
    p = Path(folder) / "patch_coords.txt"
    if not p.is_file():
        return {}
    rows = [ln.split() for ln in p.read_text().splitlines() if ln.strip()]
    head = rows[0]
    return {r[0]: dict(zip(head[1:], map(float, r[1:]))) for r in rows[1:]}


def mask_polygon(mask):
    """Largest outer contour of a binary mask as an (N, 2) float array, lightly simplified (<= 1 px)."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 1.0, True)
    return c.reshape(-1, 2).astype(float) if len(c) >= 3 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="trained run folder, e.g. runs/yolo/v3/P1_s0_<stamp>")
    ap.add_argument("--weights", default="best", help="weights file of the run without .pt: best, last or avg_epoch<a>-<b> (it must be scored: eval/<weights>/metrics.json)")
    ap.add_argument("--input", required=True, help="folder of patches (read only)")
    ap.add_argument("--um-per-px", type=float, required=True, help="µm per pixel of the input patches")
    ap.add_argument("--device", default="0", help="GPU id (nvidia-smi numbering) or cpu")
    ap.add_argument("--name", default=None, help="output folder name prefix (default <EXP>_infer_<input folder>)")
    ap.add_argument("--keep", type=float, default=0.05, help="lowest score saved in predictions.json")
    ap.add_argument("--max-det", type=int, default=300)
    args = ap.parse_args()

    cfg = load_config()
    os.environ.setdefault("YOLO_CONFIG_DIR", cfg["paths"]["ultralytics_config"])
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    run = Path(args.run).resolve()
    rc = yaml.safe_load((run / "run_config.yaml").read_text())
    s = rc["settings"]
    mode = "native" if s["trainer"] in ("ultralytics", "native_stain") else "whole"
    weights = run / "train" / "weights" / f"{args.weights}.pt"
    mfile = run / "eval" / args.weights / "metrics.json"
    if not weights.is_file() or (args.weights not in ("best", "last") and not mfile.is_file()):
        ap.error(f"{weights} or its scoring {mfile} is missing")
    thr = json.loads(mfile.read_text())["best_f1_threshold"] if mfile.is_file() else {"Crypt": 0.25, "Gland": 0.25}
    inp = Path(args.input).resolve()
    files = sorted(p for p in inp.iterdir() if p.suffix.lower() in IMG_EXT)
    coords = read_coords(inp)
    out = Path(cfg["paths"]["yolo_results"]) / f"{args.name or rc['exp'] + '_infer_' + inp.name}_{stamp()}"
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    log = RunLog(out)
    set_status(out, "RUNNING")
    cuda = args.device != "cpu"
    (out / "run_config.yaml").write_text(yaml.safe_dump({
        "task": "inference", "started": now(), "command": " ".join([sys.executable] + sys.argv),
        "model_run": str(run), "exp": rc["exp"], "weights": str(weights), "weights_sha256": sha256(weights),
        "input": str(inp), "n_patches": len(files), "um_per_px": args.um_per_px, "input_mode": mode,
        "imgsz": s.get("imgsz"), "thresholds_best_f1": thr, "keep_score": args.keep, "max_det": args.max_det,
        "device": args.device, "code_sha256": code_fingerprint("genest", "yolo")}, sort_keys=False, allow_unicode=True))
    write_versions(out / "versions.txt", "cpu" if not cuda else args.device,
                   modules=("torch", "ultralytics", "numpy", "cv2"))
    log(f"{rc['exp']} {args.weights}.pt on {len(files)} patches from {inp} ({args.um_per_px} µm/px), input '{mode}', "
        f"device {args.device}; thresholds crypt >= {thr['Crypt']}, gland >= {thr['Gland']}")

    from pycocotools import mask as mask_utils
    from ultralytics import YOLO
    from ultralytics.utils.patches import imread

    from yolo.predict import predict_native, predict_whole
    model = YOLO(str(weights))
    imgsz = int(s.get("imgsz", 1024))
    grid = int((s.get("genest") or {}).get("canvas_grid", 32))
    um2 = args.um_per_px ** 2
    results, rows, feats, summary = [], [], [], []
    try:
        for f in files:
            t0 = time.perf_counter()
            img = imread(str(f))
            h, w = img.shape[:2]
            if mode == "native":
                seen = args.um_per_px * max(h, w) / imgsz      # long side -> imgsz, as in training
                dets = predict_native(model, img, (h, w), imgsz=imgsz, max_det=args.max_det, half=cuda,
                                      device=args.device, conf=args.keep)
            else:
                fct = args.um_per_px / 0.5
                h2, w2 = max(1, round(h * fct)), max(1, round(w * fct))
                small = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA if fct < 1 else cv2.INTER_LANCZOS4)
                seen = 0.5
                dets = predict_whole(model, small, max_det=args.max_det, half=cuda, device=args.device,
                                     conf=args.keep, grid=grid, out_hw=(h, w))
            dt = time.perf_counter() - t0
            c = coords.get(f.name, {})
            ox, oy = c.get("xmin", 0.0), c.get("ymin", 0.0)
            n = {1: 0, 2: 0}
            sc = min(1.0, 2000 / max(h, w))
            ov = cv2.resize(img, (max(1, round(w * sc)), max(1, round(h * sc))), interpolation=cv2.INTER_AREA)
            for k, d in enumerate(dets):
                d["patch"] = f.name
                results.append(d)
                name = CLASS[d["category_id"]]
                if d["score"] < thr[name]:
                    continue
                m = mask_utils.decode(d["segmentation"])
                area = int(m.sum())
                ys, xs = np.nonzero(m)
                cx, cy = float(xs.mean()), float(ys.mean())
                poly = mask_polygon(m)
                del m
                n[d["category_id"]] += 1
                x, y, bw, bh = d["bbox"]
                rows.append({"patch": f.name, "id": f"{f.stem}_{k:04d}", "class": name, "score": d["score"],
                             "bbox_x": x, "bbox_y": y, "bbox_w": bw, "bbox_h": bh,
                             "centroid_x": round(cx, 1), "centroid_y": round(cy, 1),
                             "slide_centroid_x": round(cx + ox, 1), "slide_centroid_y": round(cy + oy, 1),
                             "area_px": area, "area_um2": round(area * um2, 1)})
                if poly is not None:
                    cv2.polylines(ov, [np.round(poly * sc).astype(np.int32)], True, CAT_BGR[d["category_id"]], 2,
                                  cv2.LINE_AA)
                    ring = (poly + [ox, oy]).round(1).tolist()
                    feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + [ring[0]]]},
                                  "properties": {"objectType": "detection", "id": f"{f.stem}_{k:04d}",
                                                 "classification": {"name": name}, "score": d["score"],
                                                 "patch": f.name, "area_um2": round(area * um2, 1)}})
            label = (f"{f.stem}: {n[1]} crypts (>= {thr['Crypt']}), {n[2]} glands (>= {thr['Gland']}); "
                     f"model input ~{seen:.2f} um/px")
            (tw, th), b = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(ov, (0, 0), (tw + 10, th + b + 10), (0, 0, 0), -1)
            cv2.putText(ov, label, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out / "overlays" / f"{f.stem}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
            summary.append((f.name, w, h, seen, n[1], n[2], len(dets), dt))
            log(f"  {f.name}: {w}x{h} px, model input ~{seen:.2f} µm/px, {n[1]} crypts, {n[2]} glands "
                f"(above threshold), {len(dets)} detections saved, {dt:.1f} s")
    except Exception:
        import traceback
        log("FAILED\n" + traceback.format_exc())
        set_status(out, "FAILED")
        raise
    (out / "predictions.json").write_text(json.dumps(results))
    with open(out / "detections.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["patch"])
        wr.writeheader()
        wr.writerows(rows)
    (out / "detections_slide.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    md = [f"# {rc['exp']} {args.weights}.pt on {inp.name}", "",
          f"Model run `{run}`; input {args.um_per_px} µm/px; input mode '{mode}'; instances counted at the validated "
          f"best-F1 thresholds (crypt >= {thr['Crypt']}, gland >= {thr['Gland']}).", "",
          "| patch | size (px) | model input µm/px | crypts | glands | detections saved | s |", "|---|---|---|---|---|---|---|"]
    md += [f"| {a} | {w}x{h} | {sn:.2f} | {c1} | {c2} | {nd} | {t:.1f} |" for a, w, h, sn, c1, c2, nd, t in summary]
    md.append(f"| **total** | | | **{sum(r[4] for r in summary)}** | **{sum(r[5] for r in summary)}** | | |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    set_status(out, "DONE")
    log(f"done: {len(rows)} instances above threshold -> {out}")
    print(out)


if __name__ == "__main__":
    main()
