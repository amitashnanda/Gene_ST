#!/usr/bin/env python
"""Score a src/models/fm training run on the 245 validation photos of protocol v3 with the project's evaluator
(genest.evaluation: the same metrics, frame and files as the YOLO runs, so the two can be compared image by image).

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/evaluate.py --run runs/fm/v3/<encoder>/<run folder> --device 0        best and last
  $PY src/models/fm/evaluate.py --run ... --weights best epoch_010 epoch_020               chosen weights
  $PY src/models/fm/evaluate.py --run ... --checkpoints                                    every weights/epoch_XXX.pt and avg_*.pt as well
  $PY src/models/fm/evaluate.py --run ... --weights best --tiling                          tiling diagnostics (below)
  $PY src/models/fm/evaluate.py --run ... --checkpoints --devices 0,1,2,3                  the files shared out over several GPUs

Per scored weights, <run>/eval/<name>/: predictions_val.json (COCO results, RLE masks in the 0.5 µm/px frame),
metrics.json, metrics.md, and for best and last overlays/ (per domain the 3 photos with most crypts: annotation left,
prediction right, as the YOLO runs have them). <run>/eval/summary.md lists everything scored: mask and box AP for every
class and domain, the overall numbers, and the headline rows (mean of the saved checkpoints from the run's
avg_first_epoch on (20 unless the run says otherwise), best.pt, highest file, the averaged file); it is written by
genest/report.py, the same for YOLO runs. All weights are the averaged (EMA) ones; 'last' = the averaged weights of the
last finished epoch. The photos are read from the image set the run was trained on (run setting `variant`; raw RGB
unless the run says otherwise); the ground truth is the raw set's file for every run.

--tiling (models with encoder tiles only), written to <run>/eval/<name>/tiling.json:
  overlap        the same weights predicted with encoder tiles without overlap and with 50 % overlap;
  phase          the photo predicted with two tile offsets (0 and half a tile, no overlap): predictions with score
                 >= 0.25 of one offset matched to the other (IoU >= 0.5): share matched and mean IoU of the matches.
                 1.0 / 1.0 = the tile grid does not matter.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from pycocotools import mask as mask_utils

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, data, encoders, stitch, model, engine
from common import Log, hf_env, load_config, now, run_folder, write_json  # noqa: E402
from data import WholeImages, loader
from engine import brief, build_model, gt_file, predict_photos, score_dets
from genest import evaluation as ge

CFG = load_config()


def load_weights(model, run_dir, name, device):
    f = run_dir / "weights" / f"{name}.pt"
    ck = torch.load(f, map_location="cpu", weights_only=False)
    model.load_trainable(ck["ema"] if name == "last" else ck["model"])
    tf = run_dir / "weights" / "template.pt"
    model.template = [t.to(device) for t in torch.load(tf, map_location="cpu", weights_only=True)] if tf.is_file() else None
    return None if ck["epoch"] is None else ck["epoch"] + 1          # None: a file with averaged weights (average_checkpoints.py)


def phase_consistency(model, ds, device, workers, thr=0.25, log=None):
    """Two tile offsets, no overlap: matched share and mean IoU of the matches (both directions pooled)."""
    t = model.stitch.t
    matched = total = 0
    ious = []
    for n, it in enumerate(loader(ds, workers), 1):
        img = it["image"].to(device)
        h, w = it["size05"]
        sets = []
        for phase in ((0, 0), (t // 2, t // 2)):
            rles = []
            for d in model.predict(img, min_score=thr, overlap=0.0, phase=phase):
                r = ge.rle_from_crop(d["mask"], d["x1"], d["y1"], h, w)
                if r is not None:
                    rles.append((d["label"], {"size": r["size"], "counts": r["counts"].encode("ascii")}))
            sets.append(rles)
        for a, b in ((sets[0], sets[1]), (sets[1], sets[0])):
            total += len(a)
            for c in (0, 1):
                ra, rb = [r for k, r in a if k == c], [r for k, r in b if k == c]
                if not ra or not rb:
                    continue
                best = np.asarray(mask_utils.iou(ra, rb, [0] * len(rb))).max(1)
                matched += int((best >= 0.5).sum())
                ious += best[best >= 0.5].tolist()
        if log and (n % 100 == 0 or n == len(ds)):
            log(f"  tile-offset check {n}/{len(ds)} photos")
    return {"score_threshold": thr, "instances": total, "matched_share": matched / total if total else None,
            "mean_iou_of_matches": float(np.mean(ious)) if ious else None,
            "share_of_matches_with_iou_0.9": float((np.asarray(ious) >= 0.9).mean()) if ious else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", nargs="+", default=["best", "last"])
    ap.add_argument("--checkpoints", action="store_true", help="also every weights/epoch_XXX.pt and weights/avg_*.pt")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--tiling", action="store_true")
    ap.add_argument("--overlays", type=int, default=3, help="overlay pictures per domain for best and last (0: none)")
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--redo", action="store_true", help="score again what is already scored")
    ap.add_argument("--device", default="0")
    ap.add_argument("--devices", help="several GPU ids, e.g. 0,1,2,3: the weights files still to score are shared out over them, one process per GPU")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-summary", action="store_true", help=argparse.SUPPRESS)      # internal: a per-GPU process leaves the summary to its parent
    a = ap.parse_args()
    hf_env(CFG)
    run_dir = run_folder(CFG, a.run)
    rc = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    s = rc["settings"]
    gpus = [g for g in (a.devices or "").split(",") if g]
    if gpus:
        a.device = gpus[0]
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    log = Log(run_dir / "eval" / "evaluate.log")
    names = list(a.weights)
    if a.checkpoints:
        names += [p.stem for pat in ("epoch_*.pt", "avg_*.pt") for p in sorted((run_dir / "weights").glob(pat)) if p.stem not in names]
    names = [n for n in names if (run_dir / "weights" / f"{n}.pt").is_file()]
    todo = [n for n in names if a.redo or not (run_dir / "eval" / n / "metrics.json").is_file()]
    again = set()                                   # --redo: files of a per-GPU process that failed (their old scores must not count)
    if len(gpus) > 1 and len(todo) > 1 and not a.tiling:
        # one process per GPU, each with its share of the files; what a process fails to score is scored below, one by one
        parts = [todo[i::len(gpus)] for i in range(len(gpus))]
        log(f"scoring {run_dir.name} on GPUs {', '.join(gpus)}: " + "; ".join(f"GPU {g}: {' '.join(p_)}" for g, p_ in zip(gpus, parts) if p_))
        procs = []
        for g, part in zip(gpus, parts):
            if part:
                cmd = [sys.executable, os.path.abspath(__file__), "--run", str(run_dir), "--weights", *part, "--device", g, "--no-summary", "--bootstrap", str(a.bootstrap),
                       "--overlays", str(a.overlays), "--workers", str(a.workers)] + (["--redo"] if a.redo else []) + (["--val-limit", str(a.val_limit)] if a.val_limit else [])
                procs.append((g, subprocess.Popen(cmd)))
        for (g, pr), part in zip(procs, [p_ for p_ in parts if p_]):
            code = pr.wait()
            if code:
                log(f"the scoring process of GPU {g} ended with exit code {code}; its files are scored again below")
                again |= set(part) if a.redo else set()
        a.redo = False
    over = s.get("overfit")
    variant = s.get("variant", "raw")
    ds = WholeImages(CFG, "train", limit=over, variant=variant) if over else WholeImages(CFG, "val", limit=a.val_limit, variant=variant)
    gt = ge.load_gt(gt_file(CFG, "train" if over else "val"))
    ids = [ds.meta(i)["id"] for i in range(len(ds))]
    model = None
    log(f"scoring {run_dir.name}: {names} on {len(ds)} photos of the image set {variant}" + (" (the overfit photos)" if over else ""))
    for name in names:
        out = run_dir / "eval" / name
        redo = a.redo or name in again
        scored = (out / "metrics.json").is_file() and not redo
        if scored and a.overlays and name in ("best", "last") and not (out / "overlays").is_dir():      # pictures from the stored predictions
            from yolo.evaluate import save_overlays
            save_overlays(gt, json.loads((out / "predictions_val.json").read_text()), ids, lambda i: ds.root / gt.imgs[i]["file_name"], out / "overlays",
                          json.loads((out / "metrics.json").read_text())["best_f1_threshold"], per_domain=a.overlays)
            log(f"{name}: overlays written to {out / 'overlays'}")
        if scored and not a.tiling:
            continue
        if model is None:
            model = build_model(CFG, s).to(device).eval()
        epoch = load_weights(model, run_dir, name, device)
        if not (out / "metrics.json").is_file() or redo:
            dets = predict_photos(model, ds, device, workers=a.workers, log=log)
            out.mkdir(parents=True, exist_ok=True)
            (out / "predictions_val.json").write_text(json.dumps(dets))
            m = score_dets(gt, dets, ids, nb=a.bootstrap)
            m["weights"] = {"name": name, "epoch": epoch, "run": run_dir.name, "scored": now(), "photos": len(ds), "variant": variant}
            write_json(out / "metrics.json", m)
            which = "weights of the saved epoch files averaged" if epoch is None else f"epoch {epoch}"
            (out / "metrics.md").write_text(ge.markdown(m, f"{rc['model']} {name}.pt ({which}): validation, whole photos at 0.5 µm/px"))
            if a.overlays and name in ("best", "last"):
                from yolo.evaluate import save_overlays
                save_overlays(gt, dets, ids, lambda i: ds.root / gt.imgs[i]["file_name"], out / "overlays", m["best_f1_threshold"], per_domain=a.overlays)
            b = brief(m)
            log(f"{name} ({which}): primary {b['primary']:.4f}, selection {b['selection']:.4f}, crypt ileum / colon / IHC "
                f"{b.get('crypt_he_ileum', float('nan')):.3f} / {b.get('crypt_he_colon', float('nan')):.3f} / {b.get('crypt_ihc', float('nan')):.3f}")
        if a.tiling and not s["control"] and s["tile"]:
            til = {}
            for ov in (0.0, 0.5):
                d2 = predict_photos(model, ds, device, workers=a.workers, overlap=ov)
                til[f"overlap_{int(ov * 100)}"] = brief(score_dets(gt, d2, ids, nb=1))
            til["phase"] = phase_consistency(model, ds, device, a.workers, log=log)
            write_json(out / "tiling.json", til)
            log(f"{name} tiling: primary without overlap {til['overlap_0']['primary']:.4f}, with 50 % overlap {til['overlap_50']['primary']:.4f}; "
                f"two tile offsets: {til['phase']['matched_share']:.3f} of instances matched, mean IoU {til['phase']['mean_iou_of_matches']:.3f}")
    if a.no_summary:
        return
    # ---- summary of everything scored in this run: mask and box, overall numbers, headline rows (genest/report.py)
    from genest.report import write_summary
    first = 20 if s.get("avg_first_epoch") is None else int(s["avg_first_epoch"])
    every = int(s.get("save_every") or 10)
    out = write_summary(run_dir, first_epoch=first)
    if out:
        text = out.read_text()
        if every != 10:                                     # the summary's sentence names the usual spacing of the saved files
            text = text.replace(f"(every 10th epoch from epoch {first} on)", f"(every {every}th epoch from epoch {first} on)")
        if s.get("init_from"):                              # a second stage: its files all descend from an epoch another run selected
            text = text.replace("needs no selection on the validation photos. ",
                                "needs no selection among this run's own files. **This run is a second training stage: it started from "
                                f"`{s['init_from']}`, an epoch that the earlier run chose on the validation photos. The fair reference for it is that "
                                "start point, not the earlier run's mean of checkpoints.** ")
        out.write_text(text)
    log(f"summary: {out}")


if __name__ == "__main__":
    main()
