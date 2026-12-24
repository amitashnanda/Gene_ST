#!/usr/bin/env python
"""Stage 3 on new images: YOLO26-seg on the prepared canvases, masks mapped back to the patch's own pixels, optional
SAM refinement on the raw patch. Output in the format of yolo/infer.py, so the Visium exporter works unchanged.

  cd Gene_ST;  PY=/path/to/envs/bench_yolo26/bin/python
  (first, env spatial:  python src/models/dino_yolo_sam/prepare_patches.py --input <patch folder>)
  $PY src/models/dino_yolo_sam/infer_patches.py --run runs/dino_yolo_sam/v3/train_<...> --input <patch folder> --um-per-px 0.1725
        [--weights best|last] [--device 0] [--sam] [--sam-weights sam_l.pt] [--name NAME] [--keep 0.05]
  then, for one JSON file per slide, per-detection pixel lists and a slide GeoJSON:
  PYTHONPATH=src:src/models $PY -m yolo.export_visium --result <output folder> --slide <slide image> --slide-um-per-px 0.1725
  (0.1725 µm/px = the small-intestine Visium slides A1-D1)

Differences from the old inference scripts (Gene_ST_v0/src/pipeline/5_*, 6_*): the patch is never stretched (one scale
factor, glass padding); masks come back at the patch's resolution through the exact inverse of that geometry; SAM, if
used, works on the raw patch and may only replace a YOLO mask it agrees with (sam_refine.py); `best.pt` and the
validated best-F1 thresholds are used instead of `last.pt` at a fixed 0.3.

Writes <paths.results>/<name>[_sam]_<stamp>/ : STATUS, run.log, run_config.yaml, versions.txt, predictions.json (RLE
masks in patch pixels, every detection with score >= --keep), detections.csv and detections_slide.geojson (instances
at or above the thresholds), overlays/<patch>.jpg, summary.md.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, canvas, reinhard_old, sam_refine
from common import (Log, code_sha256, load_config, read_csv, set_status, sha256, stamp, ultralytics_env,
                    write_versions)
from evaluate import plan_of, predict_canvas, to_original
from genest.evaluation import rle_from_crop
from genest.io import load_rgb

CFG = load_config()
CLASS = {1: "Crypt", 2: "Gland"}
CAT_BGR = {1: (0, 230, 255), 2: (255, 255, 0)}


def read_coords(folder):
    p = Path(folder) / "patch_coords.txt"
    if not p.is_file():
        return {}
    rows = [ln.split() for ln in p.read_text().splitlines() if ln.strip()]
    return {r[0]: dict(zip(rows[0][1:], map(float, r[1:]))) for r in rows[1:]}


def outline(mask):
    """Largest outer contour of a boolean mask crop, simplified by at most 1 px -> (N, 2) float array or None."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), 1.0, True)
    return c.reshape(-1, 2).astype(float) if len(c) >= 3 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="training run folder (runs/dino_yolo_sam/v3/train_<...>)")
    ap.add_argument("--weights", default="best", help="weights file of the run without .pt: best, last or avg_epoch<a>-<b> (it must be scored)")
    ap.add_argument("--input", required=True, help="the ORIGINAL patch folder (prepared first by prepare_patches.py)")
    ap.add_argument("--um-per-px", type=float, required=True, help="µm per pixel of the patches")
    ap.add_argument("--device", default="0")
    ap.add_argument("--sam", action="store_true")
    ap.add_argument("--sam-weights", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--keep", type=float, default=0.05, help="lowest score saved in predictions.json")
    ap.add_argument("--out-root", default=None, help="write below this folder instead of paths.results (checks)")
    a = ap.parse_args()
    ultralytics_env(CFG)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    prep_mod = __import__("prepare_patches")
    run, inp = Path(a.run).resolve(), Path(a.input).resolve()
    prep = prep_mod.prepared_dir(inp)
    if not (prep / "canvas.csv").is_file():
        raise SystemExit(f"{inp} is not prepared. First run (env spatial):\n  {CFG['envs']['spatial']} "
                         f"src/models/dino_yolo_sam/prepare_patches.py --input {inp}")
    rows_c = read_csv(prep / "canvas.csv")
    weights = run / "train" / "weights" / f"{a.weights}.pt"
    mfile = run / "eval" / a.weights / "metrics.json"
    if not weights.is_file() or (a.weights not in ("best", "last") and not mfile.is_file()):
        ap.error(f"{weights} or its scoring {mfile} is missing")
    thr = json.loads(mfile.read_text())["best_f1_threshold"] if mfile.is_file() else {"Crypt": 0.25, "Gland": 0.25}
    coords = read_coords(inp)
    out = Path(a.out_root or CFG["paths"]["results"]) / f"{a.name or run.name + '_' + inp.name}{'_sam' if a.sam else ''}_{stamp()}"
    (out / "overlays").mkdir(parents=True)
    log = Log(out / "run.log")
    set_status(out, "RUNNING")
    cuda = a.device != "cpu"
    sam = None
    if a.sam:
        from sam_refine import SamRefiner
        sam = SamRefiner(CFG, device=a.device if not cuda else f"cuda:{a.device}", weights=a.sam_weights)
    (out / "run_config.yaml").write_text(yaml.safe_dump({
        "task": "inference", "pipeline": "dino_yolo_sam", "command": " ".join(sys.argv), "exp": run.name,
        "model_run": str(run), "weights": str(weights), "weights_sha256": sha256(weights), "input": str(inp),
        "prepared": str(prep), "n_patches": len(rows_c), "um_per_px": a.um_per_px, "thresholds_best_f1": thr,
        "thresholds_from": str(mfile) if mfile.is_file() else "default 0.25 (run not scored yet)", "keep_score": a.keep,
        "sam": {"weights": str(sam.path), **sam.s} if sam else None, "device": a.device,
        "canvas": CFG["canvas"], "color": CFG["color"], "code_sha256": code_sha256()}, sort_keys=False))
    write_versions(out / "versions.txt", modules=("torch", "ultralytics", "numpy", "cv2"))
    from ultralytics import YOLO
    model = YOLO(str(weights))
    um2 = a.um_per_px ** 2
    results, rows, feats, summary = [], [], [], []
    try:
        for rc in rows_c:
            t0 = time.perf_counter()
            p = plan_of(rc)
            W, H = p["w"], p["h"]
            dets = to_original(predict_canvas(model, cv2.imread(str(prep / "images" / rc["canvas"])), conf=a.keep,
                                              half=cuda, device=a.device), p)
            raw = np.ascontiguousarray(load_rgb(inp / rc["patch"])[..., ::-1])
            if sam is not None:
                dets = sam.apply(sam.refine(raw, dets, min_score=min(thr.values())))
            c = coords.get(rc["patch"], {})
            ox, oy = c.get("xmin", 0.0), c.get("ymin", 0.0)
            sc = min(1.0, 2000 / max(H, W))
            ov = cv2.resize(raw, (max(1, round(W * sc)), max(1, round(H * sc))), interpolation=cv2.INTER_AREA)
            n, used = {1: 0, 2: 0}, 0
            stem = Path(rc["patch"]).stem
            for k, d in enumerate(dets):
                m, x1, y1 = d["mask"], d["x1"], d["y1"]
                rle = rle_from_crop(m, x1, y1, H, W)
                if rle is None:
                    continue
                cat = d["cls"] + 1
                results.append({"category_id": cat, "score": round(d["score"], 5), "segmentation": rle,
                                "bbox": [float(x1), float(y1), float(m.shape[1]), float(m.shape[0])],
                                "patch": rc["patch"], "sam": d.get("sam")})
                if d["score"] < thr[CLASS[cat]]:
                    continue
                n[cat] += 1
                used += bool(d.get("sam") and d["sam"]["used"])
                ys, xs = np.nonzero(m)
                cx, cy, area = float(xs.mean()) + x1, float(ys.mean()) + y1, int(m.sum())
                rows.append({"patch": rc["patch"], "id": f"{stem}_{k:04d}", "class": CLASS[cat], "score": round(d["score"], 5),
                             "bbox_x": x1, "bbox_y": y1, "bbox_w": m.shape[1], "bbox_h": m.shape[0],
                             "centroid_x": round(cx, 1), "centroid_y": round(cy, 1),
                             "slide_centroid_x": round(cx + ox, 1), "slide_centroid_y": round(cy + oy, 1),
                             "area_px": area, "area_um2": round(area * um2, 1),
                             "mask": "sam" if d.get("sam") and d["sam"]["used"] else "yolo"})
                poly = outline(m)
                if poly is not None:
                    poly = poly + [x1, y1]
                    cv2.polylines(ov, [np.round(poly * sc).astype(np.int32)], True, CAT_BGR[cat], 2, cv2.LINE_AA)
                    ring = (poly + [ox, oy]).round(1).tolist()
                    feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + [ring[0]]]},
                                  "properties": {"objectType": "detection", "id": f"{stem}_{k:04d}",
                                                 "classification": {"name": CLASS[cat]}, "score": round(d["score"], 5),
                                                 "patch": rc["patch"], "area_um2": round(area * um2, 1)}})
            seen = a.um_per_px / p["scale"]
            label = f"{stem}: {n[1]} crypts, {n[2]} glands; model input ~{seen:.2f} um/px" + (f"; SAM masks {used}" if sam else "")
            (tw, th), b = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(ov, (0, 0), (tw + 10, th + b + 10), (0, 0, 0), -1)
            cv2.putText(ov, label, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(out / "overlays" / f"{stem}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
            dt = time.perf_counter() - t0
            summary.append((rc["patch"], W, H, seen, n[1], n[2], used, dt))
            log(f"  {rc['patch']}: {W}x{H} px, model input ~{seen:.2f} µm/px, {n[1]} crypts, {n[2]} glands"
                + (f", SAM mask accepted for {used}" if sam else "") + f", {dt:.1f} s")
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
    md = [f"# {run.name} {a.weights}.pt on {inp.name}" + (" (YOLO + SAM)" if sam else ""), "",
          f"Input {a.um_per_px} µm/px, prepared as the training images (old Reinhard, long side -> {CFG['canvas']['size']} px, "
          f"glass padding). Instances counted at crypt >= {thr['Crypt']}, gland >= {thr['Gland']}.", "",
          "| patch | size (px) | model input µm/px | crypts | glands | SAM masks | s |", "|---|---|---|---|---|---|---|"]
    md += [f"| {nm} | {w}x{h} | {sn:.2f} | {c1} | {c2} | {u if sam else '-'} | {t:.1f} |" for nm, w, h, sn, c1, c2, u, t in summary]
    md.append(f"| **total** | | | **{sum(r[4] for r in summary)}** | **{sum(r[5] for r in summary)}** | | |")
    (out / "summary.md").write_text("\n".join(md) + "\n")
    set_status(out, "DONE")
    log(f"done: {len(rows)} instances above threshold -> {out}")
    print(out)


if __name__ == "__main__":
    main()
