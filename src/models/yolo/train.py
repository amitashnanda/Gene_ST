#!/usr/bin/env python
"""Train one YOLO26-seg experiment (src/models/yolo/configs/experiments_v3.yaml), then evaluate it. Env: bench_yolo26.
P0 family (P00 P01 P02 P04: native images, Ultralytics standard, 1 GPU) and P1 family
(P1-P4: 0.5 µm/px whole images, grouped batches, 4 GPUs); up to 200 epochs with early stopping (patience 50);
best.pt and last.pt kept and scored; epochN.pt every 10 epochs scored for learning curves (eval/curves.csv).

Start it through run.sh (background process, own run folder, console log):
  bash src/models/yolo/scripts/run.sh P0 0                    P0 = standard Ultralytics rect training, ONE GPU (Ultralytics switches
                                               rect off on multi-GPU, so this script refuses rect with >1 GPU)
  bash src/models/yolo/scripts/run.sh P1 1,2,3               P1 on 3 GPUs; add --time H (hours) to fit epochs + LR schedule to H
  bash src/models/yolo/scripts/run.sh P1 1,2,3 --smoke large    GPU smoke: largest images at the largest scale, real model and batch,
                                               2 epochs, then evaluation (memory, DDP, end-to-end check)
  bash src/models/yolo/scripts/run.sh P1 cpu --smoke small    CPU smoke: smallest images, untrained yolo26n, 1 epoch
  bash src/models/yolo/scripts/run.sh P1 1,2,3 --resume runs/yolo/v3/P1_s0_<stamp>    continue an interrupted run in its own folder
                                               (refused if code, data or GPU count differ: --allow-code-change to
                                               accept a code difference after review)

Run folder runs/yolo/v3/<EXP>[_<tag>]_<stamp>[_smoke_<mode>]/ holds run information only:
  STATUS            RUNNING | EVALUATING | DONE | FAILED | FAILED_EVAL | STOPPED (killed or node time over:
                    continue with --resume), with the time
  PID               process group of the run (stop it with: kill -- -$(cat PID))
  run.log           milestones written by this script and the evaluation
  console.log       everything printed (Ultralytics progress), written by run.sh
  run_config.yaml   resolved settings, command, provenance (sha256 of data lists, weights and every code file)
  versions.txt      host, Slurm job, Python and package versions, GPUs
  genest.yaml       P1-P3 only: batching / augmentation settings read by the trainer (env GENEST_YOLO_CFG)
  smoke_data/       smoke runs only: the image lists used
  train/            Ultralytics output: args.yaml, results.csv, weights/{best,last}.pt, plots
  eval/<best|last>/ whole-image validation results on the 0.5 µm/px ground truth (yolo/evaluate.py)
  eval/epochN/, eval/curves.csv   the saved epoch checkpoints, scored the same way (learning curves)
  train/epoch_audit.csv            per epoch: batches, images, images per update, batch-list hash
  summary.json      epochs, time, Ultralytics' best epoch, headline evaluation numbers
"""
import argparse
import csv
import json
import math
import os
import signal
import sys
import traceback
from pathlib import Path

import yaml

SRC = Path(__file__).resolve().parents[2]           # Gene_ST/src
ROOT = SRC.parent                                    # Gene_ST
for p in (SRC, SRC / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from genest.config import load_config  # noqa: E402
from genest.runs import (RunLog, code_fingerprint, data_fingerprint, now, read_list, set_status, sha256,  # noqa: E402
                         stamp, write_versions)

# the environment variable GENEST_YOLO_EXPERIMENTS selects another experiment file
EXPERIMENTS = Path(os.environ.get("GENEST_YOLO_EXPERIMENTS") or SRC / "models" / "yolo" / "configs" / "experiments_v3.yaml")
ULTRA_KEYS = ("epochs", "patience", "seed", "deterministic", "optimizer", "amp", "workers", "max_det", "close_mosaic",
              "plots", "mosaic", "mixup", "cutmix", "copy_paste", "degrees", "translate", "scale", "shear",
              "perspective", "hsv_h", "hsv_s", "hsv_v", "fliplr", "flipud", "imgsz", "rect", "cache", "save_period")
TRAINERS = {"genest": ("yolo.trainer", "GenestSegTrainer"),            # P1 family
            "ultralytics": ("yolo.native_trainer", "NativeSegTrainer"),    # P00 P01 P02 (standard + epoch audit)
            "native_stain": ("yolo.native_trainer", "NativeStainSegTrainer")}   # P04
ENV_KEYS = ("PYTHONPATH", "PYTHONNOUSERSITE", "YOLO_CONFIG_DIR", "YOLO_AUTOINSTALL", "GENEST_YOLO_CFG",
            "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF", "SLURM_JOB_ID", "GENEST_CONFIG", "GENEST_YOLO_EXPERIMENTS")


def resolve(exp):
    """common settings, then the experiment's base chain, then the experiment itself."""
    cfg = yaml.safe_load(EXPERIMENTS.read_text())
    exps = cfg["experiments"]
    if exp not in exps:
        raise SystemExit(f"unknown experiment {exp!r}; defined: {', '.join(exps)}")
    chain = [dict(exps[exp])]
    while "base" in chain[-1]:
        chain.append(dict(exps[chain[-1]["base"]]))
    out = dict(cfg["common"])
    genest = {}
    for part in reversed(chain):
        part.pop("base", None)
        genest.update(part.pop("genest", None) or {})      # merged key by key: a child changes only what it names
        out.update(part)
    out["genest"] = genest
    return out


def smoke_subset(data_yaml, out_dir, mode, n_train, n_val, solo_px=None):
    """data.yaml + lists of the smallest ('small') or largest ('large') images by pixel count (headers only).
    With solo_px (images above it train alone), 'large' takes half the largest images and half the largest images
    at or below solo_px, so both worst cases (one huge image, two images just below the limit) are tested."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None

    def pixels(f):
        with Image.open(f) as im:
            return im.size[0] * im.size[1]

    d = yaml.safe_load(Path(data_yaml).read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    lists = {}
    for split, n in (("train", n_train), ("val", n_val)):
        files = sorted(set(read_list(data_yaml, split)))
        px = {f: pixels(f) for f in files}
        ranked = sorted(files, key=px.get, reverse=(mode == "large"))
        if mode == "large" and solo_px:
            files = ranked[:n // 2] + [f for f in ranked if px[f] <= solo_px][:n - n // 2]
        else:
            files = ranked[:n]
        p = out_dir / f"{split}.txt"
        p.write_text("\n".join(files) + "\n")
        lists[split] = str(p)
    y = out_dir / "data.yaml"
    y.write_text(yaml.safe_dump({"path": str(out_dir), "train": lists["train"], "val": lists["val"],
                                 "names": d["names"]}, sort_keys=False))
    return y


def adaptive_nominal_batch(data_yaml, g, world):
    """Option 2: mean images per GPU step of the adaptive packing of the training list -> total batch for accumulation."""
    from PIL import Image
    from yolo.data import AdaptiveBatchSampler
    Image.MAX_IMAGE_PIXELS = None
    shapes = []
    for f in read_list(data_yaml, "train"):
        with Image.open(f) as im:
            shapes.append((im.size[1], im.size[0]))
    s = AdaptiveBatchSampler(shapes, True, world=world, stride=int(g.get("canvas_grid", 256)),
                             scale_range=g.get("scale_range", (0.8, 1.2)), px_per_step=float(g["px_per_step_mp"]) * 1e6,
                             max_per_step=int(g.get("max_per_step", 8)))
    return max(1, round(s.mean_images * world)), s.mean_images


def setup_env(cfg):
    """Environment for this process and the DDP workers Ultralytics spawns (set before importing ultralytics)."""
    os.environ.setdefault("YOLO_CONFIG_DIR", cfg["paths"]["ultralytics_config"])
    os.environ["YOLO_AUTOINSTALL"] = "False"
    os.environ["PYTHONNOUSERSITE"] = "1"
    pp = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p]
    os.environ["PYTHONPATH"] = ":".join([p for p in (str(SRC), str(SRC / "models")) if p not in pp] + pp)


def read_results(path):
    """Epoch count, time and Ultralytics' validation metrics (all validation images, its own frame) from results.csv.
    best epoch = the one best.pt holds: max of mask mAP50-95 + box mAP50-95 (Ultralytics 8.4 fitness)."""
    if not Path(path).is_file():
        return {}
    with open(path) as f:
        rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return {}

    def num(r, k):
        try:
            return float(r[k])
        except (KeyError, ValueError):
            return float("nan")

    def fit(r):
        v = num(r, "metrics/mAP50-95(M)") + num(r, "metrics/mAP50-95(B)")
        return v if math.isfinite(v) else -1.0

    best = max(rows, key=fit)
    keys = ["metrics/mAP50-95(M)", "metrics/mAP50(M)", "metrics/mAP50-95(B)", "metrics/mAP50(B)"]
    return {"epochs_run": len(rows), "best_epoch": int(num(best, "epoch")), "train_hours": num(rows[-1], "time") / 3600,
            "ultralytics_val_best_epoch": {k: num(best, k) for k in keys},
            "ultralytics_val_last_epoch": {k: num(rows[-1], k) for k in keys}}


def resume_check(args, run_dir, data, cfg, ngpu, log):
    """A resumed run must continue with the same code, data and GPU count as it started with."""
    first = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    now_code = code_fingerprint("genest", "yolo")
    diff_code = sorted(k for k in set(first.get("code_sha256", {})) | set(now_code)
                       if first.get("code_sha256", {}).get(k) != now_code.get(k))
    now_data = data_fingerprint(first["data"]["data_yaml"], cfg["paths"]["derived"])   # the run's own lists, now
    same_data = all(first["data"][s].get("sha256") == now_data[s].get("sha256") for s in ("train", "val"))
    problems = []
    if diff_code and not args.allow_code_change:
        problems.append(f"code differs from the run's start: {diff_code}")
    if not same_data:
        problems.append("data lists differ from the run's start")
    if int(first.get("n_gpus", ngpu)) != ngpu:
        problems.append(f"GPU count {ngpu} differs from the run's start ({first.get('n_gpus')})")
    if problems:
        log("RESUME REFUSED: " + "; ".join(problems) + " (code differences can be accepted after review with "
            "--allow-code-change)")
        raise SystemExit(3)
    log("resume check passed: same data lists and GPU count; code "
        + (f"differs in {diff_code} (accepted: --allow-code-change)" if diff_code else "identical"))


def run(args, e, gpus, ngpu, run_dir, log):
    cfg = load_config()
    setup_env(cfg)
    data = ROOT / e["data"]
    model = str(ROOT / e["model"])
    if args.smoke:
        n_train, n_val = (12, 6) if args.smoke == "small" else (16, 8)
        solo = e["genest"].get("solo_mp") if e["trainer"] == "genest" else None
        data = smoke_subset(data, run_dir / "smoke_data", args.smoke, n_train, n_val,
                            solo_px=float(solo) * 1e6 if solo else None)
        e.update(epochs=1 if args.smoke == "small" else 2)     # cache as configured: the RAM-cache path is tested too
        if args.smoke == "small":
            model = "yolo26n-seg.yaml"                  # untrained, built from the Ultralytics yaml: fast on CPU
            e.update(workers=2, max_det=30)            # an untrained model fills max_det: keep CPU validation fast
        elif e["trainer"] == "genest":
            hi = max(e["genest"].get("scale_range", [1.0, 1.0]))
            e["genest"]["scale_range"] = [hi, hi]       # every batch at the largest scale: worst-case GPU memory
    if args.epochs:
        e["epochs"] = args.epochs
    if args.patience is not None:
        e["patience"] = args.patience                   # 0 = no early stopping (Ultralytics: patience or inf)
    if args.batch_per_gpu:
        e["batch_per_gpu"] = args.batch_per_gpu
    if args.seed is not None:
        e["seed"] = args.seed
    if args.cache is not None:
        e["cache"] = False if args.cache == "false" else args.cache
    if e["trainer"] in ("genest", "native_stain"):
        gpath = run_dir / "genest.yaml"
        if not args.resume:
            gpath.write_text(yaml.safe_dump({**e["genest"], "batch_per_gpu": e["batch_per_gpu"]}, sort_keys=False))
        os.environ["GENEST_YOLO_CFG"] = str(gpath)

    tag = "" if not args.resume else f"_resume_{stamp()}"
    if args.resume:
        resume_check(args, run_dir, data, cfg, ngpu, log)
    rc = {"exp": args.exp, "what": e.get("what"), "started": now(), "command": " ".join([sys.executable] + sys.argv),
          "gpus": gpus, "n_gpus": ngpu, "smoke": args.smoke, "resume": args.resume, "time_hours": args.time,
          "trainer": e["trainer"], "settings": e,
          "data": data_fingerprint(data, cfg["paths"]["derived"]),
          "model": {"path": model, "sha256": sha256(model) if Path(model).is_file() else "built from yaml (untrained)"},
          "code_sha256": code_fingerprint("genest", "yolo"),
          "env": {k: os.environ.get(k) for k in ENV_KEYS}}
    (run_dir / f"run_config{tag}.yaml").write_text(yaml.safe_dump(rc, sort_keys=False, allow_unicode=True))
    write_versions(run_dir / f"versions{tag}.txt", gpus, modules=("torch", "torchvision", "ultralytics", "numpy", "cv2"))

    batch = e["batch_per_gpu"] * max(ngpu, 1)
    adaptive = e["trainer"] == "genest" and e["genest"].get("batching", "grouped") == "adaptive"
    if adaptive:      # Option 2: images per step vary; Ultralytics' batch only sets accumulation (nbs 64 / batch)
        batch, mean_imgs = adaptive_nominal_batch(data, e["genest"], max(ngpu, 1))
        rc["adaptive_batching"] = {"mean_images_per_step": round(mean_imgs, 3), "nominal_total_batch": batch}
        (run_dir / f"run_config{tag}.yaml").write_text(yaml.safe_dump(rc, sort_keys=False, allow_unicode=True))
    log(f"{args.exp}: {e.get('what', '')}")
    log(f"data {data} ({rc['data']['train']['entries']} train entries, {rc['data']['val']['entries']} val images)")
    if adaptive:
        g = e["genest"]
        log(f"adaptive batching (Option 2): <= {g['px_per_step_mp']} MP canvas per GPU step, <= {g.get('max_per_step', 8)} "
            f"images; mean {mean_imgs:.2f} images per step -> nominal total batch {batch} (accumulate {max(round(64 / batch), 1)})")
    log(f"model {model} | trainer {e['trainer']} | GPUs {gpus} | batch {e['batch_per_gpu']}/GPU = {batch} | "
        f"epochs {e['epochs']}" + (f" | time budget {args.time} h" if args.time and not args.smoke else ""))

    from ultralytics import YOLO

    import yolo.patches  # memory-safe YOLO26 mask assigner (same results; see the module docstring)
    log(f"applied yolo.patches: SegTaskAlignedAssigner.pair_overlaps (ultralytics {yolo.patches.PATCHED_FOR})")
    import importlib
    mod, cls = TRAINERS[e["trainer"]]
    trainer = getattr(importlib.import_module(mod), cls)
    device = "cpu" if ngpu == 0 else gpus
    if args.resume:
        last = run_dir / "train" / "weights" / "last.pt"
        if not last.is_file():
            raise FileNotFoundError(f"nothing to resume: {last}")
        log(f"resuming from {last}")
        YOLO(str(last)).train(trainer=trainer, resume=str(last), device=device, batch=batch)
    else:
        kw = {k: e[k] for k in ULTRA_KEYS if k in e}
        kw.update(data=str(data), batch=batch, device=device, project=str(run_dir), name="train", exist_ok=True,
                  val=bool(e.get("val", True)))
        if e["trainer"] == "genest":
            kw.update(fliplr=0.0, flipud=0.0, hsv_v=0.0)    # flips, brightness, contrast: done by the genest transform
        if args.time and not args.smoke:
            kw["time"] = args.time
        log("Ultralytics arguments: " + json.dumps(kw, default=str))
        YOLO(model).train(trainer=trainer, **kw)

    summary = {"exp": args.exp, "run_dir": str(run_dir), "smoke": args.smoke, "gpus": gpus, "finished": now()}
    summary.update(read_results(run_dir / "train" / "results.csv"))
    if summary.get("epochs_run"):
        u = summary["ultralytics_val_best_epoch"]
        log(f"training done: {summary['epochs_run']} epochs in {summary['train_hours']:.2f} h; Ultralytics val "
            f"(all images) best epoch {summary['best_epoch']}: mask mAP50-95 {u['metrics/mAP50-95(M)']:.4f}, "
            f"box mAP50-95 {u['metrics/mAP50-95(B)']:.4f}")
    status = "DONE"
    if not args.no_eval:
        set_status(run_dir, "EVALUATING")
        try:
            from yolo.evaluate import evaluate_run
            summary["eval"] = evaluate_run(run_dir, ("best", "last"), device="cpu" if ngpu == 0 else gpus.split(",")[0],
                                           log=log, nb=200 if args.smoke else 1000)
            if not args.no_curves and not args.smoke and ngpu:
                from yolo.evaluate import score_checkpoints
                summary["curves"] = score_checkpoints(run_dir, gpus, log=log)
            from yolo.evaluate import write_run_summary
            write_run_summary(run_dir, log)                  # eval/summary.md: mask and box, overall, checkpoint mean
        except Exception:  # noqa: BLE001 - training finished; keep its results and report the evaluation error
            log("evaluation FAILED (training finished; rerun: python -m yolo.evaluate --run <run>):\n"
                + traceback.format_exc())
            status = "FAILED_EVAL"
    summary["status"] = status
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, help="experiment id in experiments_v3.yaml (P00, P01, ...)")
    ap.add_argument("--gpus", required=True, help="GPU ids as nvidia-smi shows them, e.g. 0 or 1,2; or cpu "
                    "(Ultralytics 8.4 uses them as torch indices and never changes CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--epochs", type=int, help="override epochs")
    ap.add_argument("--patience", type=int, help="override early-stopping patience (0 = off: run every epoch)")
    ap.add_argument("--time", type=float, help="hours: Ultralytics fits the epoch count and LR schedule to this")
    ap.add_argument("--batch-per-gpu", type=int, help="override batch_per_gpu")
    ap.add_argument("--seed", type=int, help="override seed (e.g. a repeat run to measure seed variance)")
    ap.add_argument("--cache", choices=("false", "ram", "disk"),
                    help="override image caching (false: decode the PNGs on the fly, no per-process RAM copy)")
    ap.add_argument("--smoke", choices=("small", "large"),
                    help="small: smallest images, untrained yolo26n, 1 epoch (CPU); large: largest images at the "
                         "largest scale, real model and batch, 2 epochs (GPU memory and DDP check)")
    ap.add_argument("--resume", action="store_true", help="continue the run in --run-dir from train/weights/last.pt")
    ap.add_argument("--no-eval", action="store_true", help="skip the whole-image evaluation after training")
    ap.add_argument("--no-curves", action="store_true", help="skip scoring the epochN.pt checkpoints after training "
                    "(score them later: python -m yolo.evaluate --run <run> --checkpoints --devices 0,1)")
    ap.add_argument("--allow-code-change", action="store_true",
                    help="with --resume: accept code that differs from the run's start (after review)")
    args = ap.parse_args()

    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    log = RunLog(run_dir)
    gpus = args.gpus.replace(" ", "")
    ngpu = 0 if gpus == "cpu" else len([g for g in gpus.split(",") if g])
    e = resolve(args.exp)
    if e.get("rect") and ngpu > 1:
        log(f"REFUSED: {args.exp} uses rect=True, which Ultralytics switches off on more than one GPU "
            "(ultralytics/engine/trainer.py, 'rect=True is incompatible with Multi-GPU training'). "
            "Run it on one GPU, e.g. bash src/models/yolo/scripts/run.sh P0 0")
        set_status(run_dir, "FAILED")
        sys.exit(2)
    if ngpu and e.get("gpus") and ngpu != int(e["gpus"]) and not args.smoke:
        log(f"note: {args.exp} lists {e['gpus']} GPU(s), this run uses {ngpu}. The per-GPU batch stays "
            f"{args.batch_per_gpu or e['batch_per_gpu']} and accumulation keeps ~64 images per optimizer step, so "
            "training is equivalent; only the wall time differs")
    def _stopped(signum, frame):            # kill -- -PGID or the node reaching its time limit (SIGTERM)
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, _stopped)
    set_status(run_dir, "RUNNING")
    try:
        status = run(args, e, gpus, ngpu, run_dir, log)
    except KeyboardInterrupt:
        log("STOPPED (signal or Ctrl-C); continue with: bash src/models/yolo/scripts/run.sh <EXP> <GPUS> --resume <run>")
        set_status(run_dir, "STOPPED")
        raise SystemExit(130)
    except Exception:
        log("FAILED\n" + traceback.format_exc())
        set_status(run_dir, "FAILED")
        raise
    set_status(run_dir, status)
    log(f"STATUS {status}")
    if status != "DONE":            # e.g. FAILED_EVAL: non-zero exit, so a batch job is reported FAILED (and mailed)
        sys.exit(4)


if __name__ == "__main__":
    main()
