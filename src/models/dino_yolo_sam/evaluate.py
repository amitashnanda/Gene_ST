#!/usr/bin/env python
"""Score a model on the 245 validation photos of protocol v3 with the evaluator and the ground truth that every
other model of the project is scored with (genest.evaluation, dataset/derived/v3/raw_0.5um/coco/val.json; read-only
imports), so the numbers stand next to YOLO, Mask R-CNN and the foundation model.

  cd Gene_ST;  PY=/path/to/envs/bench_yolo26/bin/python
  $PY src/models/dino_yolo_sam/evaluate.py --run runs/dino_yolo_sam/v3/train_<...> [--weights best last avg_epoch21-91]
        [--val-set v3val245|seg_val] [--device 0] [--sam] [--sam-weights sam_l.pt]
  $PY src/models/dino_yolo_sam/evaluate.py --run runs/dino_yolo_sam/v3/train_<...> --checkpoints      learning curve
        (scores every saved epochN.pt and writes <run>/eval/curves.csv, in the layout of the YOLO runs)
  $PY src/models/dino_yolo_sam/evaluate.py --run runs/dino_yolo_sam/v3/train_<...> --report           only rewrite
        <run>/eval/summary.md from what is scored (CPU)
  $PY src/models/dino_yolo_sam/evaluate.py --weights-file <any YOLO-seg .pt> --out <folder> ...     (any checkpoint)

Input = this pipeline's canvases (old Reinhard, long side 1024, glass padding), predicted at exactly that size, so
Ultralytics adds no letterbox. Masks are cut back to the image region and mapped to the ground-truth frame with the
realized scale factors (canvas.py). --sam also refines the masks on the ORIGINAL images (sam_refine.py) and scores
both versions of the SAME detections, side by side.

Writes <run>/eval/<weights>/ : metrics.json, metrics.md, predictions_val.json, overlays/. The folder eval/ holds the
plain model's scores only, so <run>/eval/summary.md (genest/report.py: mean of the saved checkpoints, best.pt, the
averaged file; mask and box) reads like the summary of every other run.
--sam writes to <run>/eval_sam/<weights>/ only (SAM-refined masks, sam_use.json, sam_vs_yolo.md, sam_iou<x>/ for a
sweep; the YOLO masks of that pass in eval_sam/<weights>/yolo/); it never writes into <run>/eval/.
--checkpoints and train.py score several weights files at the same time (--jobs, config train.score_jobs): child
processes on the same GPU, because most of a scoring is CPU work. A file that is already scored on the whole
validation list is kept, so a scoring that was cut can simply be started again.
"""
import argparse
import json
import time
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, canvas, reinhard_old, sam_refine
import canvas as C  # noqa: E402
from common import (Log, cpu_budget, derived, image_path, load_config, original_path, read_csv, run_first_epoch, sha256,
                    ultralytics_env, val_all, write_json)
from genest.evaluation import load_gt, markdown, rle_from_crop, score
from genest.io import load_rgb

CFG = load_config()
SIZE = int(CFG["canvas"]["size"])
VAL_ALL = val_all(CFG)                 # list of all validation photos of the protocol (v3: v3val245)


def plan_of(b):
    return {"w": int(b["width"]), "h": int(b["height"]), "size": SIZE, "scale": float(b["scale"]),
            "new_w": int(b["new_w"]), "new_h": int(b["new_h"]), "left": int(b["left"]), "top": int(b["top"]),
            "sx": int(b["new_w"]) / int(b["width"]), "sy": int(b["new_h"]) / int(b["height"])}


def _tight(m, x1, y1):
    cols = np.flatnonzero(m.any(0))
    if cols.size == 0:
        return None
    rows = np.flatnonzero(m.any(1))
    return m[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1], x1 + int(cols[0]), y1 + int(rows[0])


def predict_canvas(model, canvas_bgr, conf=0.001, max_det=300, half=True, device=None):
    """Canvas (BGR, SIZE x SIZE) -> [{'mask' bool crop, 'x1', 'y1' (canvas px), 'score', 'cls'}]."""
    import torch
    r = model.predict(canvas_bgr, imgsz=SIZE, conf=conf, max_det=max_det, retina_masks=True,
                      quantize=16 if half else None, device=device, verbose=False)[0]
    if r.masks is None or len(r) == 0:
        return []
    cls = r.boxes.cls.int().cpu().numpy()
    sc = r.boxes.conf.float().cpu().numpy()
    out = []
    for i, ((x1, y1, _, _), m) in enumerate(r.masks.crops()):
        m = (m.float().cpu().numpy() if torch.is_tensor(m) else np.asarray(m, np.float32)) > 0.5
        t = _tight(m, int(x1), int(y1))
        if t is not None:
            out.append({"mask": t[0], "x1": t[1], "y1": t[2], "score": float(sc[i]), "cls": int(cls[i])})
    return out


def to_frame(dets, p, W, H):
    """Canvas detections -> COCO results in a W x H frame showing the whole original image."""
    out = []
    for d in dets:
        t = C.mask_crop_to_frame(d["mask"], d["x1"], d["y1"], p, W, H)
        if t is None:
            continue
        out.append(_result(t[0], t[1], t[2], W, H, d))
    return [x for x in out if x]


def rescale(dets, fx, fy, W, H):
    """Detections with mask crops in original pixels -> COCO results in the frame scaled by (fx, fy)."""
    out = []
    for d in dets:
        m, x1, y1 = d["mask"], d["x1"], d["y1"]
        h, w = m.shape
        X1, Y1 = int(round(x1 * fx)), int(round(y1 * fy))
        X2, Y2 = min(W, max(X1 + 1, int(round((x1 + w) * fx)))), min(H, max(Y1 + 1, int(round((y1 + h) * fy))))
        if X2 <= X1 or Y2 <= Y1:
            continue
        if (X2 - X1, Y2 - Y1) != (w, h):
            m = cv2.resize(m.astype(np.float32), (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_LINEAR) > 0.5
        out.append(_result(m, X1, Y1, W, H, d))
    return [x for x in out if x]


def _result(m, X1, Y1, W, H, d):
    t = _tight(m, X1, Y1)
    if t is None:
        return None
    m, X1, Y1 = t
    rle = rle_from_crop(m, X1, Y1, H, W)
    if rle is None:
        return None
    return {"category_id": d["cls"] + 1, "score": round(d["score"], 5), "segmentation": rle,
            "bbox": [float(X1), float(Y1), float(m.shape[1]), float(m.shape[0])]}


def to_original(dets, p):
    """Canvas detections -> the same detections with mask crops in ORIGINAL pixels (for SAM)."""
    out = []
    for d in dets:
        t = C.mask_crop_to_frame(d["mask"], d["x1"], d["y1"], p, p["w"], p["h"])
        if t is not None:
            out.append({**d, "mask": t[0], "x1": t[1], "y1": t[2]})
    return out


def val_items(val_set, limit=None):
    """[(uid, role, protocol_split)] of a validation list, in uid order."""
    roles = {"seg_val": ("seg_val",), VAL_ALL: ("seg_val", "extval")}[val_set]
    rows = sorted((r for r in read_csv(derived(CFG, "tables", "split.csv")) if r["role"] in roles), key=lambda r: r["uid"])
    if limit:
        step = max(1, len(rows) // limit)
        rows = rows[::step][:limit]
    return [(r["uid"], r["role"], r["protocol_split"]) for r in rows]


def sam_folder(out):
    """<run>/eval/<weights> -> <run>/eval_sam/<weights>: SAM results never sit in the folder of the plain scores."""
    out = Path(out)
    return out.parent.with_name(out.parent.name + "_sam") / out.name


def evaluate_weights(wpath, out, title, val_set=VAL_ALL, device="0", sam=None, nb=1000, limit=None, overlays=3,
                     log=print, sweep=()):
    """Predict + score one checkpoint. sam: a SamRefiner or None. sweep: extra acceptance IoUs scored from the same SAM
    pass (area ratio limits [iou, 1 / iou]). Returns {'yolo': headline, 'yolo_sam': headline, 'sam_iou<..>': ...}."""
    import torch
    from ultralytics import YOLO
    from yolo.evaluate import headline, headline_text, save_overlays
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    gt = load_gt(CFG["paths"]["val_coco"])
    uid2id = {im["extra"]["uid"]: im["id"] for im in gt.dataset["images"]}
    build = {b["uid"]: b for b in read_csv(derived(CFG, "tables", "build.csv"))}
    items = val_items(val_set, limit)
    ids = [uid2id[u] for u, _, _ in items]
    cuda = device != "cpu"
    model = YOLO(str(wpath))
    log(f"eval {Path(wpath).name}: {len(items)} images ({val_set}), device {device}, SAM "
        f"{sam.path.name if sam else 'off'}, ground truth {CFG['paths']['val_coco']}")
    variants = {"yolo_sam": (None, None), **{f"sam_iou{v:g}": (float(v), (float(v), 1 / float(v))) for v in sweep}} if sam else {}
    dets = {"yolo": [], **{k: [] for k in variants}}
    use, times = [], []
    for n, (uid, role, psplit) in enumerate(items, 1):
        p = plan_of(build[uid])
        im = gt.imgs[uid2id[uid]]
        W, H = im["width"], im["height"]
        t0 = time.perf_counter()
        cd = predict_canvas(model, cv2.imread(str(image_path(CFG, uid, role))), half=cuda, device=device)
        a = to_frame(cd, p, W, H)
        times.append(time.perf_counter() - t0)
        for x in a:
            x["image_id"] = uid2id[uid]
        dets["yolo"] += a
        if sam is not None:
            od = to_original(cd, p)
            bgr = np.ascontiguousarray(load_rgb(original_path(CFG, uid, psplit))[..., ::-1])
            od = sam.refine(bgr, od)
            for key, (iou_thr, ratio) in variants.items():
                b = rescale(sam.apply(od, iou_thr, ratio), W / p["w"], H / p["h"], W, H)
                for x in b:
                    x["image_id"] = uid2id[uid]
                dets[key] += b
            use += [{"uid": uid, "score": round(d["score"], 4), "cls": d["cls"], **d["sam"], "used": sam.accepted(d)}
                    for d in od if d["sam"]]
        if n % 20 == 0 or n == len(items):
            log(f"  {n}/{len(items)} images, {np.mean(times):.2f} s/image (YOLO), {len(dets['yolo'])} detections")
    res = {}
    frame = Path(CFG["paths"]["val_coco"]).parents[1]
    sam_dir = sam_folder(out)
    # a SAM pass never writes into the folder of the plain scores: its own YOLO masks go next to the SAM results
    keep = sam is not None
    table = []
    for key in dets:
        o = (sam_dir / "yolo" if keep else out) if key == "yolo" else (sam_dir if key == "yolo_sam" else sam_dir / key)
        o.mkdir(parents=True, exist_ok=True)
        (o / "predictions_val.json").write_text(json.dumps(dets[key]))
        m = score(gt, dets[key], img_ids=ids, nb=nb)
        m.update(weights=str(wpath), weights_sha256=sha256(wpath), masks=key, val_set=val_set, n_images=len(ids),
                 sec_per_image=float(np.mean(times)), ground_truth=CFG["paths"]["val_coco"], bootstrap=nb,
                 input=f"dino_yolo_sam canvas {SIZE}x{SIZE} (old Reinhard, glass padding)")
        write_json(o / "metrics.json", m)
        (o / "metrics.md").write_text(markdown(m, f"{title} ({'YOLO masks' if key == 'yolo' else 'YOLO + SAM masks'}): "
                                                  f"{val_set}, scored at 0.5 µm/px"))
        if overlays and key in ("yolo", "yolo_sam"):
            save_overlays(gt, dets[key], ids, lambda i: frame / gt.imgs[i]["file_name"], o / "overlays",
                          m["best_f1_threshold"], overlays)
        res[key] = headline(m)
        log(f"eval {Path(wpath).name} [{key}]: " + headline_text(res[key]))
        f3 = lambda v: "-" if v is None or not np.isfinite(v) else f"{v:.3f}"  # noqa: E731
        iou_thr = None if key == "yolo" else (sam.s["accept_iou"] if key == "yolo_sam" else variants[key][0])
        table.append({"masks": "YOLO" if key == "yolo" else f"YOLO + SAM where IoU >= {iou_thr:g}",
                      "SAM masks used": "-" if key == "yolo" else f"{sum(u['iou'] >= iou_thr and min(variants[key][1] or sam.s['area_ratio']) <= u['area_ratio'] <= max(variants[key][1] or sam.s['area_ratio']) for u in use)}/{len(use)}",
                      "primary (H&E crypt AP)": f3(res[key].get("primary_crypt_he_AP")),
                      "crypt AP ileum / colon / IHC": " / ".join(f3(res[key].get(f"crypt_mask_AP_{d}")) for d in ("he_ileum", "he_colon", "ihc")),
                      "gland AP ileum / colon / IHC": " / ".join(f3(res[key].get(f"gland_mask_AP_{d}")) for d in ("he_ileum", "he_colon", "ihc"))})
    if sam is not None:
        from common import md_table
        tried, used = len(use), sum(u["used"] for u in use)
        write_json(sam_dir / "sam_use.json", {
            "sam_weights": str(sam.path), "settings": sam.s, "tried": tried, "accepted": used,
            "median_iou_with_yolo": float(np.median([u["iou"] for u in use])) if use else None, "detections": use})
        (sam_dir / "sam_vs_yolo.md").write_text(
            f"# {title}: YOLO masks vs SAM-refined masks (same detections, {val_set}, {len(ids)} images)\n\n"
            f"SAM weights `{sam.path.name}`; tried on the {tried} detections scoring >= {sam.s.get('min_score', 0)}; the "
            f"median IoU between SAM's mask and the YOLO mask is {np.median([u['iou'] for u in use]) if use else float('nan'):.2f}. A SAM mask "
            "replaces the YOLO mask only where the two agree (IoU and area ratio).\n\n"
            + md_table(table, list(table[0].keys())) + "\n")
        log(f"SAM: tried on {tried} detections, accepted for {used} ({used / max(1, tried):.0%}) at the configured IoU >= "
            f"{sam.s['accept_iou']}; table: {sam_dir / 'sam_vs_yolo.md'}")
    del model
    if cuda:
        torch.cuda.empty_cache()
    return res


def _epochs(run):
    """{'best': epoch of best.pt, 'last': epochs run} from Ultralytics' results.csv ({} if it is missing)."""
    import csv
    res = Path(run) / "train" / "results.csv"
    if not res.is_file():
        return {}
    rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(open(res))]
    fit = [float(r["metrics/mAP50-95(M)"]) + float(r["metrics/mAP50-95(B)"]) for r in rows]
    return {"best": max(range(len(rows)), key=fit.__getitem__) + 1, "last": len(rows)} if rows else {}


def epoch_files(run):
    """The saved train/weights/epochN.pt of a run, in epoch order."""
    return sorted((Path(run) / "train" / "weights").glob("epoch*.pt"), key=lambda q: int(q.stem[5:]))


def is_scored(run, name, val_set=VAL_ALL):
    """Is train/weights/<name>.pt of a run scored on the WHOLE validation list, and is it still the same file (sha256)?
    A scoring that was cut, one of a few images (--limit) or one of an older file does not count."""
    suffix = "" if val_set == VAL_ALL else f"_{val_set}"
    mf = Path(run) / "eval" / (name + suffix) / "metrics.json"
    wp = Path(run) / "train" / "weights" / f"{name}.pt"
    if not mf.is_file() or not wp.is_file():
        return False
    try:
        m = json.loads(mf.read_text())
    except ValueError:
        return False
    return m.get("n_images") == len(val_items(val_set)) and m.get("weights_sha256") == sha256(wp)


def score_files(run, plan, val_set=VAL_ALL, device="0", jobs=1, log=print):
    """Score weights files of a run on the validation photos (YOLO masks). plan = [(name, bootstrap draws, overlays)]
    for train/weights/<name>.pt. Files already scored (is_scored) are kept. jobs > 1: that many child processes at a
    time, all on `device`: most of a scoring is CPU work (masks to the ground-truth frame, matching, bootstrap), and a
    child needs only about 2 GB of GPU memory. -> {name: {'yolo': headline}}. Raises if a file is left unscored."""
    import os
    import subprocess
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from yolo.evaluate import headline
    run = Path(run).resolve()
    suffix = "" if val_set == VAL_ALL else f"_{val_set}"
    todo = [j for j in plan if not is_scored(run, j[0], val_set)]
    if todo:
        jobs = max(1, min(int(jobs), len(todo)))
        log(f"scoring {len(todo)} weights files on device {device}, {jobs} at a time ({len(plan) - len(todo)} of {len(plan)} "
            f"were scored before): {' '.join(j[0] for j in todo)}")
        if jobs == 1:
            for n, nb, ov in todo:
                evaluate_weights(run / "train" / "weights" / f"{n}.pt", run / "eval" / (n + suffix), f"{run.name} {n}.pt",
                                 val_set, device, None, nb, None, ov, log)
        else:
            th = str(max(1, min(4, cpu_budget(10 ** 6) // jobs)))
            env = dict(os.environ, OMP_NUM_THREADS=th, MKL_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th)

            def one(job):
                n, nb, ov = job
                r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--run", str(run), "--weights", n, "--single",
                                    "--val-set", val_set, "--device", str(device), "--bootstrap", str(nb), "--overlays", str(ov)],
                                   env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                return n, r.returncode, (r.stderr or "").strip().splitlines()[-3:]

            with ThreadPoolExecutor(jobs) as ex:               # the children write their own lines into <run>/run.log
                for n, code, err in ex.map(one, todo):
                    if code:
                        log(f"scoring of {n}.pt FAILED (exit {code}): {' | '.join(err)}")
    left = [j[0] for j in plan if not is_scored(run, j[0], val_set)]
    if left:
        raise RuntimeError(f"{run.name}: not scored: {' '.join(left)}")
    return {n: {"yolo": headline(json.loads((run / "eval" / (n + suffix) / "metrics.json").read_text()))} for n, _, _ in plan}


def score_checkpoints(run, val_set=VAL_ALL, device="0", nb=200, log=print, jobs=1):
    """Learning curve: score every train/weights/epochN.pt not yet scored (YOLO masks, no overlays, nb bootstrap draws;
    epochN.pt = the model after N + 1 epochs; `jobs` files at the same time), then write the table (curves_table)."""
    run = Path(run).resolve()
    score_files(run, [(q.stem, nb, 0) for q in epoch_files(run)], val_set, device, jobs, log)
    return curves_table(run, val_set, log)


def curves_table(run, val_set=VAL_ALL, log=print):
    """<run>/eval/curves<suffix>.csv from what is scored: one row per saved checkpoint, plus best.pt and last.pt with
    their epochs. Returns the rows."""
    import csv
    from yolo.evaluate import headline
    run = Path(run).resolve()
    suffix = "" if val_set == VAL_ALL else f"_{val_set}"
    ckpts = epoch_files(run)
    ep = _epochs(run)
    rows = []
    for name in [q.stem for q in ckpts] + ["best", "last"]:
        mf = run / "eval" / (name + suffix) / "metrics.json"
        if not mf.is_file():
            continue
        h = headline(json.loads(mf.read_text()))
        row = {"checkpoint": name, "epoch": int(name[5:]) + 1 if name.startswith("epoch") else ep.get(name, name)}
        row.update({k: (round(v, 5) if isinstance(v, float) else v) for k, v in h.items()
                    if k not in ("primary_ci95", "n_images", "sec_per_image", "gpu_peak_gb")})
        rows.append(row)
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(run / "eval" / f"curves{suffix}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)
        log(f"curves: {len(rows)} rows -> {run / 'eval' / f'curves{suffix}.csv'}")
    return rows


def report(run, log=print):
    """<run>/eval/summary.md and summary_table.csv in the form every run of the project has (genest/report.py): the
    mean of the saved checkpoints from train.avg_first_epoch on (the headline), best.pt, last.pt, the averaged file;
    mask and box; every class and domain. Reads eval/<weights>/metrics.json and <run>/summary.json only (CPU)."""
    from genest.report import write_summary
    out = write_summary(Path(run).resolve(), first_epoch=run_first_epoch(CFG, run))
    log(f"summary of the scored files: {out}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="training run folder (train/weights/<name>.pt)")
    ap.add_argument("--checkpoints", action="store_true",
                    help="with --run: score every saved epochN.pt and write eval/curves.csv (learning curve); nothing else")
    ap.add_argument("--jobs", type=int, default=int(CFG["train"].get("score_jobs", 1)),
                    help="with --checkpoints: weights files scored at the same time (child processes on --device)")
    ap.add_argument("--single", action="store_true",
                    help="with --run: score the named --weights and write nothing else (the child of a parallel scoring)")
    ap.add_argument("--weights", nargs="+", default=["best", "last"])
    ap.add_argument("--weights-file", help="any YOLO-seg checkpoint instead of --run")
    ap.add_argument("--out", help="output folder for --weights-file")
    ap.add_argument("--val-set", choices=(VAL_ALL, "seg_val"), default=VAL_ALL)
    ap.add_argument("--report", action="store_true", help="with --run: only rewrite eval/summary.md from the scored files (CPU)")
    ap.add_argument("--device", default="0", help="GPU id or cpu")
    ap.add_argument("--sam", action="store_true", help="also refine with SAM on the original images and score both")
    ap.add_argument("--sam-weights", default=None)
    ap.add_argument("--sam-sweep", nargs="*", type=float, default=[],
                    help="extra acceptance IoUs scored from the same SAM pass, e.g. 0.6 0.7 0.9")
    ap.add_argument("--limit", type=int, help="only N images (check)")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--overlays", type=int, default=3)
    a = ap.parse_args()
    ultralytics_env(CFG)
    sam = None
    if a.sam:
        from sam_refine import SamRefiner
        sam = SamRefiner(CFG, device=a.device if a.device == "cpu" else f"cuda:{a.device}", weights=a.sam_weights)
    suffix = "" if a.val_set == VAL_ALL else f"_{a.val_set}"
    if a.report:
        report(Path(a.run).resolve())
        return
    if a.weights_file:
        out = Path(a.out or ".") / (Path(a.weights_file).stem + suffix)
        log = Log(out.parent / "eval.log")
        evaluate_weights(a.weights_file, out, Path(a.weights_file).name, a.val_set, a.device, sam, a.bootstrap, a.limit,
                         a.overlays, log, a.sam_sweep)
        return
    run = Path(a.run).resolve()
    log = Log(run / "run.log")
    if a.checkpoints:
        score_checkpoints(run, a.val_set, a.device, min(a.bootstrap, 200), log, a.jobs)
        return
    summary = {}
    for w in a.weights:
        wp = run / "train" / "weights" / f"{w}.pt"
        if not wp.is_file():
            log(f"eval: {wp} not found, skipped")
            continue
        summary[w] = evaluate_weights(wp, run / "eval" / (w + suffix), f"{run.name} {w}.pt", a.val_set, a.device, sam,
                                      a.bootstrap, a.limit, a.overlays, log, a.sam_sweep)
    if a.single:
        return
    write_json(run / ("eval_sam" if a.sam else "eval") / f"summary{suffix}.json", summary)
    if not a.sam and not suffix and not a.limit:
        report(run, log)


if __name__ == "__main__":
    main()
