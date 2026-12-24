#!/usr/bin/env python
"""Stage 1: distill DINOv3 features into the YOLO26 backbone on the unlabeled pool (lightly_train 0.12.4).

  cd Gene_ST
  /path/to/envs/spatial/bin/python src/models/dino_yolo_sam/distill.py [--gpus 0,1,2,3] [--tag NAME]
        [--epochs N] [--pool ssl_all|ssl_strict] [--resume RUN_DIR]        GPU node (~30-40 min)
  ... distill.py --smoke                                               CPU check: 8 images, 2 epochs, tiny crops

What the first version got wrong (Gene_ST_v0/src/pipeline/1_dinov3_pretrain.py) and what happens here:
* old: student built from 'yolo11m-seg.yaml' = RANDOM weights; backbone, neck and head never saw COCO.
  here: the student is the COCO-trained YOLO26m-seg (.pt). Only backbone layers 0-10 are distilled; neck and head
  keep their COCO weights. After training, load_check.json proves it: every backbone tensor changed, every other
  tensor is still COCO, and the exported file equals the training checkpoint.
* old: `teacher_url` (a signed link to a different, smaller model) was passed; lightly_train ignores that argument.
  here: teacher 'dinov3/vitb16', weights from the local cache (no download, no link in any file).
* old: batch_size 16 was the GLOBAL batch (4 per GPU) while the log claimed 64; 224 px crops; hue jitter 0.2; pool
  images letterboxed with BLACK bars.
  here: global batch 128, 512 px crops (crypts stay whole), low hue jitter, flips and 90 degree turns, pool images on
  glass-padded canvases in the same colour space as segmentation training.
* YOLO26 needs Ultralytics 8.4; the env with lightly_train has 8.3.218. The script puts a link to the 8.4.215 package
  (paths.vendor) first on sys.path; nothing is installed. lightly_train gets the YOLO26 model as an object.

Run folder runs/dino_yolo_sam/v3/distill_<tag>_<stamp>/ (run information only): STATUS, run.log, run_config.yaml,
versions.txt, lightly_train's own output (train.log, metrics.jsonl, checkpoints/, exported_models/exported_last.pt),
load_check.json, and exported_models/student_init.pt = the file train.py starts from.

Why student_init.pt: on several GPUs Lightning synchronizes batch norm and leaves its own batch-norm class in the
exported model, which only loads where Lightning is installed (not in the YOLO env). student_init.pt is a clean
COCO YOLO26m-seg into which the distilled backbone tensors (layers 0-10) were copied by name; it holds only Ultralytics
and torch classes. `distill.py --finish RUN_DIR` redoes the checks and this file for an existing run.
"""
import argparse
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parent
sys.path.insert(0, str(PKG / "core"))                      # common
CFG = yaml.safe_load((PKG / "configs" / "config.yaml").read_text())
sys.path.insert(0, CFG["paths"]["vendor"])                 # Ultralytics 8.4.215 (YOLO26) before the env's 8.3.218
os.environ.setdefault("LIGHTLY_TRAIN_CACHE_DIR", CFG["paths"]["lightly_cache"])
os.environ.setdefault("YOLO_CONFIG_DIR", CFG["paths"]["ultralytics_config"])
os.environ.setdefault("YOLO_OFFLINE", "1")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Inside a Slurm step (batch job, srun) Lightning sees SLURM_NTASKS, expects Slurm to have started one process per GPU
# and refuses `devices=4` when the job has --ntasks-per-node=1 ("ValueError: You set devices=4 ... does not match").
# Our jobs give ONE task all GPUs, so Lightning must start its own worker processes. Its documented switch for that is
# the job name 'interactive' (lightning_fabric/plugins/environments/slurm.py, SLURMEnvironment.detect).
if "SLURM_NTASKS" in os.environ and os.environ.get("SLURM_JOB_NAME") not in ("bash", "interactive"):
    os.environ["DYS_SLURM_JOB_NAME"] = os.environ.get("SLURM_JOB_NAME", "")
    os.environ["SLURM_JOB_NAME"] = "interactive"

from common import Log, code_sha256, derived, now, set_status, sha256, stamp, write_json, write_versions  # noqa: E402

D = CFG["distill"]
BACKBONE_LAST = 10                                          # YOLO26 backbone = layers 0-10 (C2PSA is layer 10)


def pool_dirs(name):
    """Folders of a pool list: ssl_all = pool + the other sets' validation photos (extval); ssl_strict = pool only."""
    return {"ssl_all": [str(derived(CFG, "ssl", "images")), str(derived(CFG, "extval", "images"))],
            "ssl_strict": [str(derived(CFG, "ssl", "images"))]}[name]


def student():
    import ultralytics
    from ultralytics import YOLO
    if not ultralytics.__version__.startswith("8.4."):
        raise SystemExit(f"Ultralytics {ultralytics.__version__} loaded from {ultralytics.__file__}: YOLO26 needs 8.4 "
                         f"(expected the link in {CFG['paths']['vendor']})")
    return YOLO(str(Path(CFG["paths"]["coco_weights"]) / D["student"]))


def train_kwargs(run_dir, s, resume):
    cj = D["color_jitter"]
    return dict(
        out=str(run_dir), data=s["data"], model=student(), method="distillation",
        method_args={"teacher": D["teacher"]}, epochs=s["epochs"], batch_size=s["batch_size"],
        accelerator=s["accelerator"], devices=s["devices"], num_workers=s["num_workers"], precision=s["precision"],
        seed=D["seed"],
        transform_args={
            "image_size": (s["image_size"], s["image_size"]),
            "random_resize": {"min_scale": D["min_crop_scale"], "max_scale": 1.0},
            "random_flip": {"horizontal_prob": D["hflip"], "vertical_prob": D["vflip"]},
            "random_rotation": {"prob": D["rotation_prob"], "degrees": D["rotation_degrees"]},
            "color_jitter": dict(cj), "random_gray_scale": D["gray_scale"]},
        callbacks={"model_checkpoint": {"monitor": None, "save_top_k": 1, "save_last": True,
                                        "filename": "epoch{epoch:03d}", "auto_insert_metric_name": False,
                                        "enable_version_counter": False, "every_n_epochs": s["checkpoint_every"]},
                   "model_export": {"every_n_epochs": s["export_every"]}},
        loggers={"jsonl": {"flush_logs_every_n_steps": 10}},
        loader_args={"persistent_workers": True} if s.get("persistent_workers") and s["num_workers"] > 0 else None,
        overwrite=not resume, resume_interrupted=resume)


def load_check(run_dir, log):
    """Is the exported student what it should be? backbone = the trained checkpoint, everything else = COCO."""
    import torch
    from ultralytics import YOLO
    coco = student().model.float().state_dict()
    out = run_dir / "exported_models" / "exported_last.pt"
    exp = YOLO(str(out)).model.float().state_dict()
    ck = torch.load(run_dir / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False)
    pre = "student_embedding_model.wrapped_model._backbone."
    trained = {"model." + k[len(pre):]: v for k, v in ck["state_dict"].items() if k.startswith(pre)}
    is_bb = lambda k: int(k.split(".")[1]) <= BACKBONE_LAST  # noqa: E731
    fl = [k for k, v in exp.items() if v.is_floating_point()]
    bb, rest = [k for k in fl if is_bb(k)], [k for k in fl if not is_bb(k)]
    r = {"export": str(out), "export_sha256": sha256(out), "checkpoint_epoch": int(ck.get("epoch", -1)) + 1,
         "tensors": len(exp), "backbone_tensors": len(bb), "other_tensors": len(rest),
         "backbone_equal_to_checkpoint": sum(k in trained and torch.allclose(exp[k], trained[k].float(), rtol=1e-2, atol=1e-3) for k in bb),
         "backbone_changed_vs_coco": sum(not torch.allclose(exp[k], coco[k], rtol=1e-3, atol=1e-5) for k in bb),
         "other_equal_to_coco": sum(torch.allclose(exp[k], coco[k], rtol=1e-2, atol=1e-3) for k in rest),
         "keys_equal_to_coco_model": set(exp) == set(coco)}
    # weights of conv / norm layers in the backbone must all have moved; running statistics may stay put in a smoke run
    w = [k for k in bb if k.endswith((".weight", ".bias"))]
    r["backbone_weights_changed_vs_coco"] = f"{sum(not torch.allclose(exp[k], coco[k], rtol=1e-3, atol=1e-5) for k in w)}/{len(w)}"
    # a full run moves every backbone tensor; a few-step smoke run leaves some within the tolerance
    need = 0.5 if int(ck.get("global_step", 0)) < 100 else 0.9
    r["ok"] = (r["backbone_equal_to_checkpoint"] == len(bb) and r["other_equal_to_coco"] == len(rest)
               and r["keys_equal_to_coco_model"] and r["backbone_changed_vs_coco"] >= need * len(bb))
    write_json(run_dir / "load_check.json", r)
    log(f"load check: backbone {r['backbone_equal_to_checkpoint']}/{len(bb)} tensors equal the checkpoint, "
        f"{r['backbone_changed_vs_coco']}/{len(bb)} differ from COCO; neck and head {r['other_equal_to_coco']}/{len(rest)} "
        f"still COCO -> {'OK' if r['ok'] else 'PROBLEM'}")
    return r


def clean_init(run_dir, log):
    """exported_models/student_init.pt: COCO YOLO26m-seg with the distilled backbone tensors copied in by name."""
    import torch
    from ultralytics import YOLO
    exp = YOLO(str(run_dir / "exported_models" / "exported_last.pt")).model.float().state_dict()
    model = student()                                         # fresh from the COCO file: Ultralytics classes only
    sd = model.model.state_dict()
    bb = [k for k in sd if int(k.split(".")[1]) <= BACKBONE_LAST]
    missing = [k for k in bb if k not in exp or exp[k].shape != sd[k].shape]
    if missing:
        raise RuntimeError(f"{len(missing)} backbone tensors missing or of another shape in the export, e.g. {missing[:3]}")
    for k in bb:
        sd[k] = exp[k].to(sd[k].dtype)
    model.model.load_state_dict(sd, strict=True)
    out = run_dir / "exported_models" / "student_init.pt"
    model.save(str(out))
    back = YOLO(str(out)).model
    foreign = sorted({type(m).__module__ for m in back.modules()
                      if not type(m).__module__.startswith(("torch", "ultralytics"))})
    bsd = back.float().state_dict()
    same = sum(torch.allclose(bsd[k].float(), exp[k].float(), rtol=1e-2, atol=1e-3) for k in bb if bsd[k].is_floating_point())
    nfl = sum(bsd[k].is_floating_point() for k in bb)
    r = {"file": str(out), "sha256": sha256(out), "backbone_tensors_copied": len(bb), "backbone_equal_to_export": f"{same}/{nfl}",
         "foreign_module_classes": foreign, "ok": not foreign and same == nfl}
    log(f"student_init.pt: {len(bb)} backbone tensors copied into a clean COCO model; {same}/{nfl} equal the export; "
        f"classes from other packages: {foreign or 'none'} -> {'OK' if r['ok'] else 'PROBLEM'}")
    return r


def finish(run_dir, log):
    """Checks and the clean starting file of a trained run (also used by --finish)."""
    r = load_check(run_dir, log)
    r["student_init"] = clean_init(run_dir, log)
    r["ok"] = r["ok"] and r["student_init"]["ok"]
    write_json(run_dir / "load_check.json", r)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finish", help="run folder of a trained run: redo the checks and student_init.pt, then exit")
    ap.add_argument("--gpus", default="0,1,2,3", help="GPU ids (nvidia-smi numbering)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--pool", choices=("ssl_all", "ssl_strict"), default=CFG["split"]["ssl_list"])
    ap.add_argument("--resume", help="run folder to continue (checkpoints/last.ckpt)")
    ap.add_argument("--smoke", action="store_true", help="CPU: 8 images, 2 epochs, 224 px crops")
    a = ap.parse_args()

    if a.finish:
        run_dir = Path(a.finish).resolve()
        log = Log(run_dir / "run.log")
        r = finish(run_dir, log)
        set_status(run_dir, "DONE" if r["ok"] else "DONE_WITH_WARNINGS")
        log(f"STATUS {'DONE' if r['ok'] else 'DONE_WITH_WARNINGS'} (checks redone with --finish)")
        return

    import lightly_train
    child = os.environ.get("DYS_DISTILL_RUN")              # a DDP worker re-running this script: train only
    if child:
        lightly_train.train(**train_kwargs(Path(child), json.loads(os.environ["DYS_DISTILL_SET"]),
                                           os.environ.get("DYS_DISTILL_RESUME") == "1"))
        return

    resume = a.resume is not None
    runs = Path(CFG["paths"]["runs"])
    if resume:
        run_dir = Path(a.resume).resolve()
        if not (run_dir / "checkpoints" / "last.ckpt").is_file():
            raise SystemExit(f"cannot resume: {run_dir}/checkpoints/last.ckpt not found")
        s = yaml.safe_load((run_dir / "run_config.yaml").read_text())["settings"]
    else:
        name = "distill" + (f"_{a.tag}" if a.tag else "") + f"_{stamp()}" + ("_smoke" if a.smoke else "")
        run_dir = runs / name
        run_dir.mkdir(parents=True)
        gpus = [int(g) for g in a.gpus.split(",") if g != ""]
        s = {"pool": a.pool, "data": pool_dirs(a.pool), "epochs": a.epochs or D["epochs"], "batch_size": D["batch_size"],
             "accelerator": "gpu", "devices": len(gpus), "gpus": a.gpus, "num_workers": D["num_workers"],
             "precision": D["precision"], "image_size": D["image_size"],
             "persistent_workers": bool(D.get("persistent_workers", False)),
             "checkpoint_every": D["checkpoint_every_n_epochs"], "export_every": D["export_every_n_epochs"]}
        # the last epoch must be checkpointed (load_check compares the export with it): use an interval that divides the
        # number of epochs
        s["checkpoint_every"] = next(k for k in range(min(s["checkpoint_every"], s["epochs"]), 0, -1) if s["epochs"] % k == 0)
        s["export_every"] = min(s["export_every"], s["epochs"])
        if a.smoke:
            d = run_dir / "smoke_data"
            d.mkdir()
            for f in sorted(Path(pool_dirs("ssl_strict")[0]).glob("*.png"))[::150][:8]:
                shutil.copy2(f, d / f.name)
            s.update(data=[str(d)], epochs=a.epochs or 2, batch_size=4, accelerator="cpu", devices=1, gpus="cpu",
                     num_workers=2, precision="32-true", image_size=224, checkpoint_every=1, export_every=1)
    log = Log(run_dir / "run.log")
    if s["accelerator"] == "gpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = s["gpus"]
    os.environ.update(DYS_DISTILL_RUN=str(run_dir), DYS_DISTILL_SET=json.dumps(s), DYS_DISTILL_RESUME="1" if resume else "0")
    set_status(run_dir, "RUNNING")
    try:
        n = sum(len([f for f in os.listdir(d) if f.lower().endswith(".png")]) for d in s["data"])
        steps = max(1, n // s["batch_size"]) * s["epochs"]
        if not resume:
            teacher = Path(CFG["paths"]["lightly_cache"]) / "models" / "dinov3_vitb16_lvd1689m.pth"
            coco = Path(CFG["paths"]["coco_weights"]) / D["student"]
            (run_dir / "run_config.yaml").write_text(yaml.safe_dump({
                "stage": "distill", "settings": s, "distill": D, "images": n, "steps": steps, "smoke": a.smoke,
                "teacher_weights": {"path": str(teacher), "sha256": sha256(teacher) if teacher.is_file() else None},
                "student_init": {"path": str(coco), "sha256": sha256(coco)},
                "command": " ".join(sys.argv), "code_sha256": code_sha256()}, sort_keys=False))
            write_versions(run_dir / "versions.txt")
        log(f"{'resuming' if resume else 'starting'} distillation: teacher {D['teacher']} -> student {D['student']} "
            f"(backbone layers 0-{BACKBONE_LAST}); pool {s['pool']} = {n} images; {s['epochs']} epochs, global batch "
            f"{s['batch_size']} on {s['devices']} {s['accelerator']} device(s) -> about {steps} updates; crops "
            f"{s['image_size']} px")
        lightly_train.train(**train_kwargs(run_dir, s, resume))
        del os.environ["DYS_DISTILL_RUN"]
        r = finish(run_dir, log)
        loss = None
        mj = run_dir / "metrics.jsonl"
        if mj.is_file():
            vals = [json.loads(ln).get("train_loss") for ln in mj.read_text().splitlines() if ln.strip()]
            vals = [v for v in vals if v is not None]
            loss = {"first": vals[0], "last": vals[-1], "min": min(vals), "logged": len(vals)} if vals else None
        write_json(run_dir / "summary.json", {"run_dir": str(run_dir), "finished": now(), "images": n, "updates": steps, "train_loss": loss, "load_check": r,
                                              "next": f"python src/models/dino_yolo_sam/train.py --init dino --distill-run {run_dir}"})
        log(f"train loss {loss}")
        set_status(run_dir, "DONE" if r["ok"] else "DONE_WITH_WARNINGS")
        log(f"STATUS {'DONE' if r['ok'] else 'DONE_WITH_WARNINGS'}; next: train.py --init dino --distill-run {run_dir}")
    except SystemExit:
        set_status(run_dir, "FAILED")
        raise
    except BaseException:
        log("FAILED\n" + traceback.format_exc())
        set_status(run_dir, "FAILED")
        raise


if __name__ == "__main__":
    main()
