#!/usr/bin/env python
"""Predict the validation images of a YOLO run on whole images and score them on the 0.5 µm/px ground truth.

  cd Gene_ST; PYTHONPATH=src:src/models python -m yolo.evaluate --run runs/yolo/v3/P1_s0_<stamp> [--weights best last]
      [--device 0] [--overlays 3]          (env bench_yolo26; train.py runs this automatically after training)

The input follows how the run was trained:
* P0 (trainer 'ultralytics'): the original image, long side resized to imgsz as in training; masks are mapped to the
  0.5 µm/px frame of dataset/derived/raw_0.5um.
* P1-P3 (trainer 'genest'): the whole 0.5 µm/px image of the run's dataset variant, padded to a multiple of 32.
Ground truth: <variant>/coco/val.json (P0: raw_0.5um/coco/val.json), limited to the run's validation list.
Writes <run>/eval/<weights>/:
  predictions_val.json    COCO results, RLE masks in the 0.5 µm/px frame (the format every model will produce)
  metrics.json, metrics.md    per domain and class: mask/box AP, object P/R/F1, bootstrap CIs (genest.evaluation)
  overlays/               ground truth | prediction at the best-F1 score threshold (crypt yellow, gland cyan)
Learning curves: python -m yolo.evaluate --run <run> --checkpoints --devices 0,1,2,3
  scores every train/weights/epochN.pt (Ultralytics save_period; N is 0-based, so epochN.pt holds the weights after
  epoch N+1) into eval/epochN/ and writes eval/curves.csv; checkpoints already scored are skipped.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils

SRC = Path(__file__).resolve().parents[2]
for p in (SRC, SRC / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from genest.config import derived, load_config, write_json  # noqa: E402
from genest.evaluation import CLASSES, DOMAINS, domain_images, load_gt, markdown, score  # noqa: E402
from genest.runs import RunLog, read_list, set_status, sha256  # noqa: E402

CAT_BGR = {1: (0, 230, 255), 2: (255, 255, 0)}      # crypt yellow, gland cyan


def _outline(img, mask, s, color):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = [np.round(c.astype(np.float32) * s).astype(np.int32) for c in cs]
    cv2.polylines(img, cs, True, color, 2, cv2.LINE_AA)


def _label(img, text):
    scale = max(0.45, img.shape[1] / 1600 * 0.8)
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(img, (0, 0), (tw + 10, th + base + 10), (0, 0, 0), -1)
    cv2.putText(img, text, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def save_overlays(gt, dets, ids, image_path, out_dir, thr, per_domain=3, max_side=1600):
    """Per domain, the images with the most crypts: ground truth (left) | predictions >= best-F1 threshold (right)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_img = defaultdict(list)
    for d in dets:
        by_img[d["image_id"]].append(d)
    dom = domain_images(gt, ids)
    for name in DOMAINS:
        pick = sorted(dom[name], key=lambda i: (-len(gt.getAnnIds(imgIds=[i], catIds=[1])), i))[:per_domain]
        for iid in pick:
            img = cv2.imread(str(image_path(iid)))
            h, w = img.shape[:2]
            s = min(1.0, max_side / max(h, w))
            base = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) \
                if s < 1 else img
            left, right = base.copy(), base.copy()
            n_gt, n_pr = {1: 0, 2: 0}, {1: 0, 2: 0}
            for a in gt.loadAnns(gt.getAnnIds(imgIds=[iid])):
                _outline(left, gt.annToMask(a), s, CAT_BGR[a["category_id"]])
                n_gt[a["category_id"]] += 1
            for p in by_img.get(iid, []):
                if p["score"] >= thr[CLASSES[p["category_id"]]]:
                    _outline(right, mask_utils.decode(p["segmentation"]), s, CAT_BGR[p["category_id"]])
                    n_pr[p["category_id"]] += 1
            _label(left, f"ground truth: {n_gt[1]} crypts, {n_gt[2]} glands")
            _label(right, f"predicted (crypt >= {thr['Crypt']:.2f}, gland >= {thr['Gland']:.2f}): "
                          f"{n_pr[1]} crypts, {n_pr[2]} glands")
            sep = np.full((base.shape[0], 8, 3), 255, np.uint8)
            uid = gt.imgs[iid]["extra"]["uid"]
            cv2.imwrite(str(out_dir / f"{name}_{uid}.jpg"), np.hstack([left, sep, right]),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])


def headline(m):
    h = {"selection_mAP": m["selection"]["value"], "n_images": m.get("n_images"),
         "sec_per_image": m.get("sec_per_image"), "gpu_peak_gb": m.get("gpu_peak_gb")}
    if "primary" in m:
        h["primary_crypt_he_AP"] = m["primary"]["value"]
        h["primary_ci95"] = m["primary"]["ci95"]
    for d, r in m["domains"].items():
        for c, v in r["classes"].items():
            h[f"{c.lower()}_mask_AP_{d}"] = v["mask"]["AP"]
    return h


def headline_text(h):
    def f(v):
        return "-" if v is None or not np.isfinite(v) else f"{v:.3f}"
    parts = []
    if "primary_crypt_he_AP" in h:
        parts.append(f"PRIMARY crypt mask AP on H&E {f(h['primary_crypt_he_AP'])} "
                     f"[{f(h['primary_ci95'][0])}, {f(h['primary_ci95'][1])}]")
    parts.append(f"selection (mean of 3 domains x 2 classes) {f(h['selection_mAP'])}")
    for c in ("crypt", "gland"):
        parts.append(f"{c} AP ileum/colon/IHC " + "/".join(f(h.get(f"{c}_mask_AP_{d}")) for d in DOMAINS))
    parts.append(f"{h['sec_per_image']:.2f} s/image")
    return "; ".join(parts)


def eval_dir_name(iou=None):
    """Folder of the scoring results inside a run: 'eval' for the standard scoring (Ultralytics' prediction default for
    the duplicate removal), 'eval_iou<value>' when another NMS overlap is asked for (e.g. eval_iou0.7)."""
    return "eval" if iou is None else f"eval_iou{float(iou):g}"


def evaluate_run(run_dir, weights=("best", "last"), device="0", n_overlay=3, nb=1000, log=print, iou=None):
    """device: GPU id as Ultralytics 8.4 takes it (a torch index; equals the physical id when CUDA_VISIBLE_DEVICES is
    not set; Ultralytics never changes CUDA_VISIBLE_DEVICES) or 'cpu'. Returns {weights: headline numbers}.
    iou: NMS overlap of the predictor (None: its default); results then go to <run>/eval_iou<value>/, not eval/."""
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.patches import imread
    from ultralytics.utils.torch_utils import select_device

    from yolo.predict import predict_native, predict_whole

    run_dir = Path(run_dir).resolve()
    rc = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    s = rc["settings"]
    mode = "native" if s["trainer"] in ("ultralytics", "native_stain") else "whole"
    files = read_list(rc["data"]["data_yaml"], "val")
    cfg = load_config()
    frame_dir = derived(cfg, cfg["variants"]["raw"]) if mode == "native" else Path(files[0]).parents[2]
    gt_path = frame_dir / "coco" / "val.json"
    gt = load_gt(gt_path)
    uid2id = {im["extra"]["uid"]: im["id"] for im in gt.dataset["images"]}
    ids = [uid2id[Path(f).stem] for f in files]
    max_det, imgsz = int(s.get("max_det", 300)), int(s.get("imgsz", 1024))
    cuda = device != "cpu"
    dev = select_device(device, verbose=False) if cuda else None     # the torch device predictions run on
    results = {}
    for wname in weights:
        wpath = run_dir / "train" / "weights" / f"{wname}.pt"
        if not wpath.is_file():
            log(f"eval: {wpath} not found, skipped")
            continue
        out = run_dir / eval_dir_name(iou) / wname
        out.mkdir(parents=True, exist_ok=True)
        log(f"eval {wname}.pt: {len(files)} validation images, input '{mode}', device {device}, ground truth {gt_path}"
            + ("" if iou is None else f", NMS IoU {iou} -> {out.parent.name}/"))
        model = YOLO(str(wpath))
        dets, times, peak = [], [], None
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)
        for n, (f, iid) in enumerate(zip(files, ids), 1):
            img = imread(f)                      # as the Ultralytics loader reads it (BGR)
            if img is None:
                raise FileNotFoundError(f)
            im = gt.imgs[iid]
            t0 = time.perf_counter()
            if mode == "whole":
                if img.shape[:2] != (im["height"], im["width"]):
                    raise ValueError(f"{f}: size {img.shape[:2]} differs from the ground truth "
                                     f"{(im['height'], im['width'])}")
                pred = predict_whole(model, img, max_det=max_det, half=cuda, device=device,
                                     grid=int((s.get("genest") or {}).get("canvas_grid", 32)), iou=iou)
            else:
                pred = predict_native(model, img, (im["height"], im["width"]), imgsz=imgsz, max_det=max_det,
                                      half=cuda, device=device, iou=iou)
            times.append(time.perf_counter() - t0)
            for p in pred:
                p["image_id"] = iid
            dets += pred
            if n % 50 == 0 or n == len(files):
                log(f"  {n}/{len(files)} images, {np.mean(times):.2f} s/image, {len(dets)} detections")
        if cuda:
            peak = round(torch.cuda.max_memory_allocated(dev) / 1e9, 2)
        (out / "predictions_val.json").write_text(json.dumps(dets))
        m = score(gt, dets, img_ids=ids, nb=nb)
        used_iou = getattr(getattr(getattr(model, "predictor", None), "args", None), "iou", None)   # what the predictor applied
        m.update(run=str(run_dir), exp=rc["exp"], weights=str(wpath), weights_sha256=sha256(wpath), input=mode,
                 ground_truth=str(gt_path), n_images=len(ids), sec_per_image=float(np.mean(times)),
                 gpu_peak_gb=peak, bootstrap=nb, nms_iou=None if used_iou is None else float(used_iou))
        write_json(out / "metrics.json", m)
        (out / "metrics.md").write_text(markdown(m, f"{rc['exp']} {wname}.pt: validation, whole images at 0.5 µm/px"
                                                    + ("" if iou is None else f", NMS IoU {iou}")))
        if n_overlay:
            save_overlays(gt, dets, ids, lambda i: frame_dir / gt.imgs[i]["file_name"], out / "overlays",
                          m["best_f1_threshold"], n_overlay)
        results[wname] = headline(m)
        log(f"eval {wname}.pt: " + headline_text(results[wname]))
        del model
        if cuda:
            torch.cuda.empty_cache()
    return results


def score_checkpoints(run_dir, devices, nb=200, log=print, iou=None):
    """Score every train/weights/epochN.pt not yet scored, one subprocess per GPU in parallel (no overlays, nb
    bootstrap samples), then write eval/curves.csv (one row per checkpoint, plus best and last). Returns the rows.
    iou: as evaluate_run (everything then lives in eval_iou<value>/)."""
    run_dir = Path(run_dir).resolve()
    ev = eval_dir_name(iou)
    wdir = run_dir / "train" / "weights"
    ckpts = sorted(wdir.glob("epoch*.pt"), key=lambda q: int(q.stem[5:]))
    todo = [q.stem for q in ckpts if not (run_dir / ev / q.stem / "metrics.json").is_file()]
    devs = [d for d in str(devices).split(",") if d] or ["0"]
    if todo:
        log(f"curves: scoring {len(todo)} checkpoints on GPU(s) {','.join(devs)}")
        env = dict(os.environ, PYTHONPATH=":".join([str(SRC), str(SRC / "models")] + [x for x in os.environ.get("PYTHONPATH", "").split(":") if x]))
        procs = []
        for i, d in enumerate(devs):
            part = todo[i::len(devs)]
            if part:
                procs.append(subprocess.Popen([sys.executable, "-m", "yolo.evaluate", "--run", str(run_dir), "--weights",
                                               *part, "--device", d, "--overlays", "0", "--bootstrap", str(nb),
                                               "--no-summary", "--no-report"] + ([] if iou is None else ["--iou", str(iou)]),
                                              env=env, cwd=str(run_dir)))
        bad = [p.wait() for p in procs]
        if any(bad):
            log(f"curves: {sum(1 for b in bad if b)} scoring process(es) failed (exit codes {bad})")
    rows = []
    for name in [q.stem for q in ckpts] + ["best", "last"]:
        mf = run_dir / ev / name / "metrics.json"
        if not mf.is_file():
            continue
        h = headline(json.loads(mf.read_text()))
        ep = int(name[5:]) + 1 if name.startswith("epoch") else name
        row = {"checkpoint": name, "epoch": ep}
        row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in h.items()
                    if k not in ("primary_ci95", "n_images", "sec_per_image", "gpu_peak_gb")})
        rows.append(row)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(run_dir / ev / "curves.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        log(f"curves: {len(rows)} rows -> {run_dir / ev / 'curves.csv'}")
    return rows


def write_run_summary(run_dir, log=print, iou=None):
    """eval/summary.md and summary_table.csv: every scored file with mask and box AP, the overall numbers and the mean of
    the saved checkpoints (genest/report.py; the same file a foundation-model run gets). A report never fails a run."""
    try:
        from genest.report import write_summary
        log(f"summary: {write_summary(run_dir, eval_dir=eval_dir_name(iou))}")
    except Exception as e:  # noqa: BLE001
        log(f"summary not written: {e!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder, e.g. runs/yolo/v3/P1_s0_<stamp>")
    ap.add_argument("--weights", nargs="+", default=["best", "last"])
    ap.add_argument("--device", default="0", help="physical GPU id, or cpu")
    ap.add_argument("--overlays", type=int, default=3, help="overlay images per domain (0: none)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--checkpoints", action="store_true", help="score all epochN.pt (learning curves) on --devices")
    ap.add_argument("--devices", default="0", help="with --checkpoints: GPU ids, one scoring process each")
    ap.add_argument("--no-summary", action="store_true", help="do not add the results to summary.json")
    ap.add_argument("--no-report", action="store_true", help="do not rewrite the run's summary.md (used by the per-GPU subprocesses)")
    ap.add_argument("--iou", type=float, help="NMS overlap of the predictor instead of its default (0.5 in Ultralytics 8.4), e.g. 0.7 as "
                                              "Ultralytics' own validation; results go to <run>/eval_iou<value>/ and summary.json is not touched")
    args = ap.parse_args()
    run_dir = Path(args.run).resolve()
    os.environ.setdefault("YOLO_CONFIG_DIR", load_config()["paths"]["ultralytics_config"])
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    log = RunLog(run_dir)
    log("evaluation: " + " ".join(sys.argv))
    if args.checkpoints:
        score_checkpoints(run_dir, args.devices, nb=min(args.bootstrap, 200), log=log, iou=args.iou)
        write_run_summary(run_dir, log, args.iou)
        return
    res = evaluate_run(run_dir, args.weights, args.device, args.overlays, args.bootstrap, log, iou=args.iou)
    if not args.no_report:
        write_run_summary(run_dir, log, args.iou)
    if args.no_summary or args.iou is not None:
        return
    sp = run_dir / "summary.json"
    if sp.is_file():
        summary = json.loads(sp.read_text())
        summary.setdefault("eval", {}).update(res)
        sp.write_text(json.dumps(summary, indent=1, default=str))
    st = run_dir / "STATUS"
    if res and st.is_file() and st.read_text().startswith("FAILED_EVAL"):
        set_status(run_dir, "DONE")


if __name__ == "__main__":
    main()
