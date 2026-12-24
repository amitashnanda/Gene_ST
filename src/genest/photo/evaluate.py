"""Score a whole-photo run on the validation photos of protocol v3 with the project's evaluator (genest.evaluation:
the same metrics, frame and files as the YOLO and foundation-model runs, so all can be compared image by image).
Started through a model folder's own evaluate.py (`python -m maskrcnn.evaluate --run runs/maskrcnn/v3/<run>`).

  --weights best last           the weights files to score (default: best and last)
  --checkpoints                 also every weights/epoch_XXX.pt and every averaged file weights/avg_*.pt
  --devices 0,1,2,3             the files spread over several GPUs (one process each)

Per scored weights, <run>/eval/<name>/: predictions_val.json (COCO results, RLE masks in the 0.5 µm/px frame),
metrics.json, metrics.md, and for best and last overlays/ (per domain the 3 photos with most crypts: annotation left,
prediction right). <run>/eval/summary.md lists everything scored: mask and box AP for every class and domain, the
overall numbers, and the headline rows (mean of the saved checkpoints from epoch 20 on, best.pt, averaged file); it
is written by genest/report.py, the same for every model. All weights are the averaged (EMA) ones; 'last' = the
averaged weights of the last finished epoch; avg_epoch<a>-<b>.pt = the mean of the saved epoch files (no epoch of its
own). The photos are those of the run's image set (run_config.yaml, settings.variant); the ground truth is the same
file for every image set. What is already scored is skipped (--redo scores it again).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from genest import evaluation as ge

from .common import SRC, Log, now, write_json
from .data import WholeImages
from .engine import brief, predict_photos, score_dets


def load_weights(model, run_dir, name):
    """-> the epoch the weights belong to (None for an averaged file)."""
    ck = torch.load(run_dir / "weights" / f"{name}.pt", map_location="cpu", weights_only=False)
    model.load_trainable(ck["ema"] if name == "last" else ck["model"])
    return None if ck.get("epoch") is None else ck["epoch"] + 1


def spread(spec, a, run_dir, names, devices, log):
    """Several devices: one process per device, each with its share of the weights files; this process waits.
    -> number of processes that failed."""
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["PYTHONPATH"] = f"{SRC}{os.pathsep}{SRC / 'models'}" + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    procs = []
    for k, dev in enumerate(devices):
        part = names[k::len(devices)]
        if not part:
            continue
        cmd = [sys.executable, "-m", spec.module("evaluate"), "--run", str(run_dir), "--weights", *part, "--device", dev, "--no-summary",
               "--bootstrap", str(a.bootstrap), "--overlays", str(a.overlays), "--workers", str(a.workers)]
        cmd += (["--redo"] if a.redo else []) + (["--val-limit", str(a.val_limit)] if a.val_limit else [])
        log(f"device {dev}: {part}")
        procs.append((dev, subprocess.Popen(cmd, env=env)))
    bad = 0
    for dev, p in procs:
        code = p.wait()
        if code:
            bad += 1
            log(f"device {dev}: scoring ended with exit code {code}")
    return bad


def main(spec, doc=None):
    cfg = spec.cfg
    ap = argparse.ArgumentParser(description=(doc or "") + "\n\n" + __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", nargs="+", default=["best", "last"])
    ap.add_argument("--checkpoints", action="store_true", help="also every weights/epoch_XXX.pt and every averaged file weights/avg_*.pt")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--overlays", type=int, default=3, help="overlay pictures per domain for best and last (0: none)")
    ap.add_argument("--val-limit", type=int, help="default: the run's own --val-limit (none for a full run)")
    ap.add_argument("--redo", action="store_true", help="score again what is already scored")
    ap.add_argument("--device", default="0")
    ap.add_argument("--devices", help="several GPU ids, e.g. 0,1,2,3: the weights files are spread over them (then --device is ignored)")
    ap.add_argument("--no-summary", action="store_true", help="do not write eval/summary.md (the processes started by --devices)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    run_dir = Path(a.run).resolve()
    if run_dir.parent != Path(cfg["paths"]["runs"]).resolve():
        raise SystemExit(f"--run must name a run folder directly below {cfg['paths']['runs']}")
    rc = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    s = rc["settings"]
    a.val_limit = a.val_limit or s.get("val_limit")
    first = s.get("avg_first_epoch", 20)      # the summary's "mean of the saved checkpoints" uses the same files as the averaged file
    log = Log(run_dir / "eval" / "evaluate.log")
    names = list(a.weights)
    if a.checkpoints:
        names += [p.stem for pat in ("epoch_*.pt", "avg_*.pt") for p in sorted((run_dir / "weights").glob(pat)) if p.stem not in names]
    names = [n for n in names if (run_dir / "weights" / f"{n}.pt").is_file()]
    devices = a.devices.split(",") if a.devices else [a.device]
    if len(devices) > 1 and len(names) > 1:
        log(f"scoring {run_dir.name}: {len(names)} weights files on devices {', '.join(devices)}")
        bad = spread(spec, a, run_dir, names, devices, log)
        from genest.report import write_summary
        log(f"summary: {write_summary(run_dir, first_epoch=first)}")
        sys.exit(1 if bad else 0)
    device = "cpu" if devices[0] == "cpu" else f"cuda:{devices[0]}"
    over, variant = s.get("overfit"), s["variant"]
    ds = WholeImages(cfg, "train", limit=over, variant=variant) if over else WholeImages(cfg, "val", limit=a.val_limit, variant=variant)
    gt = ge.load_gt(ds.gt_path)
    ids = [ds.meta(i)["id"] for i in range(len(ds))]
    model = None
    log(f"scoring {run_dir.name}: {names} on {len(ds)} photos of image set {variant}" + (" (the overfit photos)" if over else ""))
    for name in names:
        out = run_dir / "eval" / name
        scored = (out / "metrics.json").is_file() and not a.redo
        if scored and a.overlays and name in ("best", "last") and not (out / "overlays").is_dir():      # pictures from the stored predictions
            from yolo.evaluate import save_overlays
            save_overlays(gt, json.loads((out / "predictions_val.json").read_text()), ids, lambda i: ds.root / gt.imgs[i]["file_name"], out / "overlays",
                          json.loads((out / "metrics.json").read_text())["best_f1_threshold"], per_domain=a.overlays)
            log(f"{name}: overlays written to {out / 'overlays'}")
        if scored:
            continue
        if model is None:
            model = spec.build(cfg, s).to(device).eval()
        epoch = load_weights(model, run_dir, name)
        dets = predict_photos(model, ds, device, workers=a.workers, log=log)
        out.mkdir(parents=True, exist_ok=True)
        (out / "predictions_val.json").write_text(json.dumps(dets))
        m = score_dets(gt, dets, ids, nb=a.bootstrap)
        m["weights"] = {"name": name, "epoch": epoch, "run": run_dir.name, "scored": now(), "photos": len(ds), "image_set": variant}
        write_json(out / "metrics.json", m)
        which = f"epoch {epoch}" if epoch is not None else "mean of the saved epoch files"
        (out / "metrics.md").write_text(ge.markdown(m, f"{rc['model']} {name}.pt ({which}): validation, image set {variant}, scored in the 0.5 µm/px frame"))
        if a.overlays and name in ("best", "last"):
            from yolo.evaluate import save_overlays
            save_overlays(gt, dets, ids, lambda i: ds.root / gt.imgs[i]["file_name"], out / "overlays", m["best_f1_threshold"], per_domain=a.overlays)
        b = brief(m)
        f4 = lambda v: "–" if v is None or v != v else f"{v:.4f}"  # noqa: E731
        log(f"{name} ({which}): primary {f4(b['primary'])}, selection {f4(b['selection'])}, crypt ileum / colon / IHC "
            f"{f4(b.get('crypt_he_ileum'))} / {f4(b.get('crypt_he_colon'))} / {f4(b.get('crypt_ihc'))}")
    if not a.no_summary:
        from genest.report import write_summary
        log(f"summary: {write_summary(run_dir, first_epoch=first)}")
