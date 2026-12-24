#!/usr/bin/env python
"""Stage 2: YOLO26m-seg on the segmentation set (all of RUQ and NCI, half of BLB), from COCO weights or from the
DINOv3-distilled backbone.

  cd Gene_ST;  PY=/path/to/envs/bench_yolo26/bin/python
  $PY src/models/dino_yolo_sam/train.py --init coco --gpus 0                                   control arm
  $PY src/models/dino_yolo_sam/train.py --init dino --distill-run runs/dino_yolo_sam/v3/distill_<...> --gpus 1
        [--epochs 200] [--patience 50] [--batch 16] [--val-set v3val245|seg_val] [--seed 0] [--tag NAME] [--no-eval]
        [--curves]      after training also: score every saved epochN.pt (learning curve: eval/curves.csv), average
                        the saved files from epoch 20 on into one weights file and score it
        [--score-jobs 6]  weights files scored at the same time after training (child processes on the run's GPU)
        [--save-period N] [--avg-first-epoch N]   short tests only: a 3-epoch run can then make and score an averaged file
  $PY src/models/dino_yolo_sam/train.py --finish runs/dino_yolo_sam/v3/train_<...> [--gpus 0]   a run whose training
        finished but whose scoring was cut off: score what is not scored yet, write the summary. No training.
  $PY src/models/dino_yolo_sam/train.py --init coco --smoke                                    CPU check (minutes)
(One 40 GB A100 per arm is enough. Version 1 measured about 24 s per epoch for 1,118
training images with 31 validation images; version 3 has 1,013 training images and validates on 245 every epoch.)

Rule of a run (protocol v3, as the YOLO runs): up to 200 epochs, early stopping with patience 50; Ultralytics validates
after every epoch on --val-set and keeps as best.pt the epoch with the highest box + mask mAP50:95 there. Scoring after
training is always on the 245 validation photos of protocol v3 with the project's evaluator (evaluate.py), and
<run>/eval/summary.md lists the mean of the saved checkpoints (headline), best.pt, last.pt and the averaged file.

The two arms differ ONLY in the starting weights of backbone layers 0-10, so their difference is the effect of the
distillation: 'coco' = yolo26m-seg.pt; 'dino' = the same file with the backbone replaced by the distilled one
(student_init.pt of the distillation run; init_check proves backbone != COCO and neck + head == COCO before training starts).

What the first version got wrong (Gene_ST_v0/src/pipeline/3_train_yolo11_segmentation.py) and what happens here:
* old: started from an export whose neck and head were random (student built from yaml), never from COCO;
* old: mosaic 1.0, rotation up to +-90 degrees, translate 0.2, scale 0.5, mixup 0.1, copy-paste 0.3: crypts were cut,
  blended and pasted. here: flips and +-10 % brightness only (as the P0 family of the protocol); nothing is cut;
* old: `cos_lr` never passed although "cosine" was configured; warmup_bias_lr 0.1 = 100 x lr0 with AdamW; settings that
  Ultralytics ignored (seg loss gain, focal loss, class weights, dropout). here: Ultralytics' own optimizer choice and
  schedule, as in the YOLO runs of the protocol (P0 family), so results are comparable with them;
* old: imgsz (768, 1024) was silently reduced to 1024 and the 1024x768 images were letterboxed with grey bars.
  here: the canvases are 1024x1024 already (glass padding), so Ultralytics adds nothing;
* old: random image split with shared tissue; here: tissue-group validation (make_split.py);
* old: `last.pt` used downstream. here: best.pt and last.pt are both kept and scored (evaluate.py).

Run folder runs/dino_yolo_sam/v3/train_<init>[_tag]_<stamp>/ (run information only): STATUS, PID, run.log, console of
Ultralytics in train/, run_config.yaml, versions.txt, eval/, summary.json.
"""
import argparse
import os
import subprocess
import sys
import traceback
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, canvas, reinhard_old, sam_refine
from common import (SRC, Log, code_sha256, derived, list_sha256, load_config, run_first_epoch, set_status, sha256, stamp,
                    ultralytics_env, val_all, write_json, write_versions)

CFG = load_config()
T = CFG["train"]
BACKBONE_LAST = 10
VAL_ALL = val_all(CFG)                 # list of all validation photos of the protocol (v3: v3val245)


def average_checkpoints(run_dir, first_epoch, log):
    """One weights file with the saved epoch files from `first_epoch` on averaged (src/models/yolo/average_checkpoints.py, the
    script the YOLO runs of the protocol use; CPU; an existing file is kept). -> its path, or None if the run saved
    fewer than two such files."""
    cmd = [sys.executable, "-m", "yolo.average_checkpoints", "--run", str(run_dir), "--first-epoch", str(int(first_epoch))]
    r = subprocess.run(cmd, cwd=str(SRC / "models"), capture_output=True, text=True)
    out = sorted((run_dir / "train" / "weights").glob("avg_epoch*.pt"))
    if r.returncode or not out:
        log(f"no averaged-weights file ({(r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else 'exit ' + str(r.returncode)})")
        return None
    log(f"averaged-weights file: {out[-1]}")
    return out[-1]


def score_run(run_dir, gpu, curves, jobs, log):
    """Scoring of a trained run on the validation photos of the protocol: best.pt and last.pt; with `curves` also every
    saved epochN.pt and the file with the saved checkpoints averaged. `jobs` files at the same time. What is scored
    already is kept, so this can be called again after a cut. -> the scoring part of summary.json."""
    from evaluate import curves_table, epoch_files, score_files
    wdir = run_dir / "train" / "weights"
    plan = [(w, 1000, 3) for w in ("best", "last") if (wdir / f"{w}.pt").is_file()]
    out = {}
    if curves:
        plan += [(q.stem, 200, 0) for q in epoch_files(run_dir)]
        avg = average_checkpoints(run_dir, run_first_epoch(CFG, run_dir), log)
        if avg is not None:
            out["averaged_file"] = avg.name
            plan.append((avg.stem, 1000, 0))
    out["eval"] = score_files(run_dir, plan, VAL_ALL, gpu, jobs, log)
    if curves:
        out["curve_rows"] = len(curves_table(run_dir, VAL_ALL, log))
    return out


def finish(a):
    """--finish RUN: the scoring and the summary of a run whose training finished (summary.json holds its epochs)."""
    import json
    run_dir = Path(a.finish).resolve()
    sj = run_dir / "summary.json"
    summary = json.loads(sj.read_text()) if sj.is_file() else {}
    if not summary.get("epochs_run") or not (run_dir / "train" / "weights" / "last.pt").is_file():
        raise SystemExit(f"{run_dir}: the training did not finish (no epochs in summary.json, or no last.pt); "
                         "--finish only redoes the scoring of a trained run")
    rc = yaml.safe_load((run_dir / "run_config.yaml").read_text())
    log = Log(run_dir / "run.log")
    gpu = [g for g in a.gpus.split(",") if g != ""][0]
    curves = a.curves or bool(rc.get("curves"))
    log(f"--finish: scoring of the trained run ({summary['epochs_run']} epochs) on GPU {gpu}, curves {curves}")
    set_status(run_dir, "EVALUATING")
    try:
        summary.update(score_run(run_dir, gpu, curves, a.score_jobs, log))
        write_json(sj, summary)
        from evaluate import report
        report(run_dir, log)
    except BaseException:
        log("evaluation FAILED (training finished; again: train.py --finish <run>):\n" + traceback.format_exc())
        set_status(run_dir, "FAILED_EVAL")
        raise
    set_status(run_dir, "DONE")
    log("STATUS DONE")


def init_check(weights, coco, log):
    """How do the starting weights differ from COCO? -> dict (backbone / other tensors changed)."""
    import torch
    from ultralytics import YOLO
    a = YOLO(str(weights)).model.float().state_dict()
    c = YOLO(str(coco)).model.float().state_dict()
    fl = [k for k, v in a.items() if v.is_floating_point() and k in c and v.shape == c[k].shape]
    bb = [k for k in fl if int(k.split(".")[1]) <= BACKBONE_LAST]
    rest = [k for k in fl if int(k.split(".")[1]) > BACKBONE_LAST]
    diff = lambda ks: sum(not torch.allclose(a[k], c[k], rtol=1e-2, atol=1e-3) for k in ks)  # noqa: E731
    r = {"weights": str(weights), "same_keys_as_coco": set(a) == set(c), "backbone_tensors": len(bb),
         "backbone_changed_vs_coco": diff(bb), "other_tensors": len(rest), "other_changed_vs_coco": diff(rest)}
    log(f"init check: backbone {r['backbone_changed_vs_coco']}/{len(bb)} tensors differ from COCO; neck and head "
        f"{r['other_changed_vs_coco']}/{len(rest)} differ from COCO")
    return r


def smoke_data(run_dir):
    """Tiny data file: 6 training and 3 validation canvases."""
    d = run_dir / "smoke_data"
    d.mkdir()
    tr = derived(CFG, "lists", "seg_train.txt").read_text().split()[::120][:6]
    va = derived(CFG, "lists", "seg_val.txt").read_text().split()[::10][:3]
    (d / "train.txt").write_text("\n".join(tr) + "\n")
    (d / "val.txt").write_text("\n".join(va) + "\n")
    y = d / "data.yaml"
    y.write_text(yaml.safe_dump({"path": str(d), "train": "train.txt", "val": "val.txt",
                                 "names": {0: "Crypt", 1: "Gland"}}, sort_keys=False))
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", choices=("coco", "dino"))
    ap.add_argument("--finish", help="run folder of a TRAINED run: redo its scoring and summary (no training), then exit")
    ap.add_argument("--distill-run", help="distillation run folder (for --init dino)")
    ap.add_argument("--gpus", default="0", help="GPU ids (nvidia-smi numbering), e.g. 0 or 0,1")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--patience", type=int, help="early-stopping patience; 0 = off")
    ap.add_argument("--batch", type=int, help="images per GPU")
    ap.add_argument("--val-set", choices=("seg_val", VAL_ALL), default=T["val_set"],
                    help="validation images during training (early stopping, best.pt)")
    ap.add_argument("--seed", type=int, default=T["seed"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--no-eval", action="store_true", help="skip the scoring on the validation photos after training")
    ap.add_argument("--curves", action="store_true",
                    help="after training also score every saved epochN.pt on the validation photos (eval/curves.csv), and "
                         "make and score the file with the saved checkpoints averaged")
    ap.add_argument("--score-jobs", type=int, default=int(T.get("score_jobs", 1)),
                    help="weights files scored at the same time after training (child processes on the run's GPU)")
    ap.add_argument("--save-period", type=int, help="short tests only: save epochN.pt every N epochs (config: 10)")
    ap.add_argument("--avg-first-epoch", type=int,
                    help="short tests only: first epoch of the checkpoint mean and of the averaged file (config: 20)")
    ap.add_argument("--smoke", action="store_true", help="CPU: 6 + 3 images, 1 epoch")
    a = ap.parse_args()
    ultralytics_env(CFG)
    if a.finish:
        return finish(a)
    if not a.init:
        ap.error("--init coco|dino is required (or --finish RUN)")

    coco = Path(CFG["paths"]["coco_weights"]) / T["inits"]["coco"]
    if a.init == "dino":
        if not a.distill_run:
            raise SystemExit("--init dino needs --distill-run <distillation run folder>")
        dr = Path(a.distill_run).resolve()
        weights = dr / "exported_models" / "student_init.pt"      # clean COCO model + distilled backbone (distill.py)
        st = (dr / "STATUS").read_text().split()[0] if (dr / "STATUS").is_file() else "?"
        if not weights.is_file() or not st.startswith("DONE"):
            raise SystemExit(f"{dr}: STATUS {st}, student_init.pt {'found' if weights.is_file() else 'missing'}: not a "
                             f"finished distillation run (redo its last step: distill.py --finish {dr})")
    else:
        weights = coco
    gpus = [g for g in a.gpus.split(",") if g != ""]
    device = "cpu" if a.smoke else (int(gpus[0]) if len(gpus) == 1 else [int(g) for g in gpus])
    name = f"train_{a.init}" + (f"_{a.tag}" if a.tag else "") + f"_{stamp()}" + ("_smoke" if a.smoke else "")
    run_dir = Path(CFG["paths"]["runs"]) / name
    run_dir.mkdir(parents=True)
    log = Log(run_dir / "run.log")
    (run_dir / "PID").write_text(f"{os.getpid()}\n")
    set_status(run_dir, "RUNNING")
    try:
        data = smoke_data(run_dir) if a.smoke else derived(CFG, {"seg_val": "data.yaml", VAL_ALL: f"data_{VAL_ALL}.yaml"}[a.val_set])
        epochs = 1 if a.smoke else (a.epochs or T["epochs"])
        patience = T["patience"] if a.patience is None else a.patience
        per_gpu = 2 if a.smoke else (a.batch or T["batch"])
        save_period = T["save_period"] if a.save_period is None else a.save_period
        first_epoch = int(T["avg_first_epoch"] if a.avg_first_epoch is None else a.avg_first_epoch)
        kw = dict(data=str(data), imgsz=T["imgsz"], rect=False, epochs=epochs, patience=patience,
                  batch=per_gpu * (1 if a.smoke else len(gpus)), device=device, workers=2 if a.smoke else T["workers"],
                  seed=a.seed, deterministic=False, optimizer=T["optimizer"], amp=True, max_det=30 if a.smoke else 300,
                  save_period=-1 if a.smoke else save_period, cache=False if a.smoke else "ram", val=True,
                  plots=not a.smoke, project=str(run_dir), name="train", exist_ok=True, **T["aug"])
        chk = init_check(weights, coco, log)
        if a.init == "dino" and (chk["backbone_changed_vs_coco"] == 0 or chk["other_changed_vs_coco"] != 0
                                 or not chk["same_keys_as_coco"]):
            raise SystemExit("the distillation export is not 'COCO with a distilled backbone' (see the init check); stopping")
        if a.init == "coco" and chk["backbone_changed_vs_coco"] + chk["other_changed_vs_coco"] != 0:
            raise SystemExit("the COCO weights differ from themselves?")
        lists = {k: str(derived(CFG, "lists", f"{k}.txt")) for k in ("seg_train", a.val_set)}
        (run_dir / "run_config.yaml").write_text(yaml.safe_dump({
            "stage": "train", "init": a.init, "weights": {"path": str(weights), "sha256": sha256(weights)},
            "coco_weights_sha256": sha256(coco), "distill_run": a.distill_run, "init_check": chk, "smoke": a.smoke,
            "version": CFG["version"], "protocol": dict(CFG["protocol"]), "scored_on": VAL_ALL,
            "avg_first_epoch": first_epoch, "curves": bool(a.curves), "score_jobs": a.score_jobs,
            "val_set": a.val_set, "gpus": a.gpus, "ultralytics_args": {k: v for k, v in kw.items()},
            "lists_sha256": {k: list_sha256(v) for k, v in lists.items()},
            "dataset": {"root": str(derived(CFG)), "canvas": CFG["canvas"], "color": CFG["color"]},
            "command": " ".join(sys.argv), "code_sha256": code_sha256()}, sort_keys=False, default_flow_style=False))
        write_versions(run_dir / "versions.txt", modules=("torch", "torchvision", "numpy", "cv2", "ultralytics"))
        log(f"training YOLO26m-seg, init {a.init} ({weights}); data {data}; {epochs} epochs, patience {patience} "
            f"({'off' if not patience else 'on'}), batch {kw['batch']}, device {device}")
        from ultralytics import YOLO
        YOLO(str(weights)).train(**kw)
        summary = {"run_dir": str(run_dir), "init": a.init, "val_set": a.val_set}
        res = run_dir / "train" / "results.csv"
        if res.is_file():
            import csv
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(open(res))]
            fit = [float(r["metrics/mAP50-95(M)"]) + float(r["metrics/mAP50-95(B)"]) for r in rows]
            b = max(range(len(rows)), key=fit.__getitem__)
            summary.update(epochs_run=len(rows), best_epoch=b + 1, train_hours=round(float(rows[-1]["time"]) / 3600, 3),
                           ultralytics_val_best={"mask_mAP50-95": float(rows[b]["metrics/mAP50-95(M)"]),
                                                 "box_mAP50-95": float(rows[b]["metrics/mAP50-95(B)"])})
            log(f"training done: {len(rows)} epochs; Ultralytics val best epoch {b + 1}: mask mAP50-95 "
                f"{summary['ultralytics_val_best']['mask_mAP50-95']:.4f}")
        status = "DONE"
        write_json(run_dir / "summary.json", summary)      # the training part; --finish needs it if the scoring is cut
        if not a.no_eval:
            set_status(run_dir, "EVALUATING")
            try:
                if a.smoke:
                    from evaluate import evaluate_weights
                    summary["eval"] = {}
                    for w in ("best", "last"):
                        wp = run_dir / "train" / "weights" / f"{w}.pt"
                        if wp.is_file():
                            summary["eval"][w] = evaluate_weights(wp, run_dir / "eval" / w, f"{run_dir.name} {w}.pt", "seg_val",
                                                                  "cpu", None, 100, 3, 0, log)
                else:
                    import gc
                    import torch
                    gc.collect()                            # the training's GPU memory back to the card: the scoring
                    torch.cuda.empty_cache()                # children need room on it
                    log(f"GPU memory still held by this process after training: {torch.cuda.memory_reserved() / 2 ** 30:.1f} GB")
                    summary.update(score_run(run_dir, gpus[0], a.curves, a.score_jobs, log))
            except Exception:  # noqa: BLE001 - training finished; keep it and report the scoring error
                log("evaluation FAILED (training finished; again: train.py --finish <run>):\n" + traceback.format_exc())
                status = "FAILED_EVAL"
        write_json(run_dir / "summary.json", summary)
        if not a.no_eval and not a.smoke and status == "DONE":
            try:                                            # needs summary.json (epochs of best.pt and last.pt)
                from evaluate import report
                report(run_dir, log)
            except Exception:  # noqa: BLE001 - the scores are stored; only the summary page is missing
                log("summary page FAILED (rerun: evaluate.py --run <run> --report):\n" + traceback.format_exc())
        set_status(run_dir, status)
        log(f"STATUS {status}")
    except SystemExit as e:
        log(f"stopped: {e}")
        set_status(run_dir, "FAILED")
        raise
    except BaseException:
        log("FAILED\n" + traceback.format_exc())
        set_status(run_dir, "FAILED")
        raise


if __name__ == "__main__":
    main()
