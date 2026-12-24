"""The training run of the whole-photo models (src/models/maskrcnn, src/models/mask2former, src/models/unet): one implementation, started
through a model folder's own train.py (`python -m maskrcnn.train ...`, or its run.sh).

Rule of a run: up to --epochs, early stopping with --patience (benchmark: 200 / 50, as YOLO). The validation photos
are scored every --val-every 5 epochs with the averaged weights (EMA); selection score = mask AP50:95 + box AP50:95
over all validation photos (engine.py). Training stops when the best validation lies `patience` epochs back. AdamW,
warm-up, polynomial decay over --epochs; a pretrained backbone at lr x --backbone-mult. H&E photos twice per epoch;
flips, quarter turns, zoom +-20 %, brightness / contrast +-10 %. Defaults of every option: the model's config.yaml.

One optimizer step = --accum 4 photos of similar size (data.TrainPhotos.epoch_groups). On one GPU they are processed
one after another and their gradients added; with --devices each GPU takes its share of the step (4 GPUs: one photo
each) and the gradients are averaged over the GPUs, so the recipe and the number of steps per epoch are the same and
only the wall-clock time changes. Every GPU runs its own process with its own copy of the model; rank 0 keeps the
averaged weights, writes all files and scores; validation photos are split over the GPUs.

Run folder runs/<model>/v3/<arch>_<image set>[_tag]_<stamp>/ (run info only, no code): STATUS, PID and console.log
(run.sh), process, run.log, run_config.yaml, versions.txt, history.csv (one row per epoch), val.jsonl (one line per
validation), weights/last.pt (resume), weights/best.pt (averaged weights of the best validation), weights/epoch_XXX.pt
(averaged weights, every --save-every 10th epoch), logs/rank<k>.log (the other GPUs' processes), summary.json.
When training ends (STATUS EVALUATING): average_checkpoints writes weights/avg_epoch<a>-<b>.pt (the mean of the saved
epoch files from --avg-first-epoch on), then evaluate scores best, last, every saved epoch file and the averaged file,
spread over the run's GPUs (eval/, eval/summary.md); then STATUS DONE. `--finish <run>` repeats only these last steps
(the time of the GPU node ended during scoring); `--resume <run>` continues training from weights/last.pt.

STATUS words: RUNNING, EVALUATING, DONE, FAILED, FAILED_EVAL.
"""
import argparse
import csv
import ctypes
import datetime
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml

from genest import evaluation as ge

from .common import SRC, VARIANTS, Log, code_sha256, gt_file, image_root, load_config, now, set_status, sha256, stamp, write_json, write_versions
from .data import TrainPhotos, WholeImages, passthrough
from .engine import EMA, brief, cpu_state, predict_photos, save_atomic, score_dets

TRAIN_KEYS = ("variant", "epochs", "patience", "val_every", "save_every", "avg_first_epoch", "accum", "group_chunk", "lr", "weight_decay",
              "backbone_mult", "warmup_epochs", "ema", "clip", "seed", "train_limit", "val_limit", "overfit", "fixed_epochs", "zoom", "jitter", "workers")


class Spec:
    """One model folder: its settings and how its model is built.
    package: src/models/<model>; arch: first part of the run-folder names; title: the model in words;
    build(cfg, settings) -> PhotoModel."""

    def __init__(self, package, arch, title, build):
        self.cfg = load_config(package)
        self.name, self.arch, self.title, self.build = self.cfg["name"], arch, title, build

    def module(self, script):
        return f"{self.name}.{script}"


class RankSampler(torch.utils.data.Sampler):
    """This GPU's photos of one epoch, in step order: of every group of `group` photos (one optimizer step), GPU `rank`
    takes `group / world`. Depends on (seed, epoch) only, so a resumed run continues with the photos, augmentations and
    grouping it would have had."""

    def __init__(self, ds, rank, world, group, chunk):
        self.ds, self.rank, self.world, self.group, self.chunk, self.epoch = ds, rank, world, group, chunk, 0
        self.share = group // world

    def groups(self):
        return self.ds.epoch_groups(self.epoch, self.group, self.chunk)

    def __len__(self):
        return len(self.groups()) * self.share

    def __iter__(self):
        a, b = self.rank * self.share, (self.rank + 1) * self.share
        return iter([i for g in self.groups() for i in g[a:b]])


class Sync:
    """The few collective operations of a run on several GPUs (no-ops on one GPU)."""

    def __init__(self, world, device):
        self.world, self.device = world, device

    def grads(self, params, valid):
        """Average the gradients of one optimizer step over all its valid photos (this GPU's and the others').
        -> number of valid photos of the step. Every GPU must call this once per step."""
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]
                         + [torch.tensor([float(valid)], device=self.device)])
        if self.world > 1:
            dist.all_reduce(flat)
        n = int(round(float(flat[-1])))
        if n:
            flat = flat / n
            off = 0
            for p in params:
                k = p.numel()
                p.grad = flat[off:off + k].view_as(p).clone()
                off += k
        return n

    def params_from_rank0(self, params):
        """Every GPU takes rank 0's values. -> largest difference a GPU had to rank 0 (0.0 = the copies were in step)."""
        if self.world == 1:
            return 0.0
        mine = torch.cat([p.detach().reshape(-1) for p in params])
        ref = mine.clone()
        dist.broadcast(ref, 0)
        diff = (mine - ref).abs().max().reshape(1)
        dist.all_reduce(diff, op=dist.ReduceOp.MAX)
        off = 0
        with torch.no_grad():
            for p in params:
                k = p.numel()
                p.copy_(ref[off:off + k].view_as(p))
                off += k
        return float(diff)

    def total(self, values):
        t = torch.tensor(values, dtype=torch.float64, device=self.device)
        if self.world > 1:
            dist.all_reduce(t)
        return t.tolist()

    def largest(self, value):
        t = torch.tensor([float(value)], device=self.device)
        if self.world > 1:
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
        return float(t)

    def flag(self, value):
        """rank 0's integer, on every GPU."""
        t = torch.tensor([int(value)], device=self.device)
        if self.world > 1:
            dist.broadcast(t, 0)
        return int(t)

    def barrier(self):
        if self.world > 1:
            dist.barrier()


def replace_text(path, text):
    """Write a text file through a temporary file (a cut-off process leaves the old file or the new one, never half)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def lr_factor(step, total, warm):
    if step < warm:
        return (step + 1) / warm
    return max(0.01, (1 - (step - warm) / max(1, total - warm)) ** 0.9)


def train(spec, s, run_dir, log, device, resume, rank=0, world=1):
    cfg = spec.cfg
    main_rank = rank == 0
    sync = Sync(world, device)
    torch.manual_seed(s["seed"])
    np.random.seed(s["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if s["accum"] % world:
        raise SystemExit(f"--accum {s['accum']} photos per step cannot be shared equally by {world} GPUs")
    share = s["accum"] // world
    model = spec.build(cfg, s).to(device)
    groups = model.param_groups(s["lr"], s["weight_decay"], s["backbone_mult"])
    for g in groups:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    params = [p for g in groups for p in g["params"]]
    sync.params_from_rank0(params)                                      # identical start on every GPU
    torch.manual_seed(s["seed"] * 100003 + rank)                        # from here on every GPU draws its own random numbers (drop path, the
    #                                                                     detector's sampling): the photos of one step must not share them
    ema = EMA(model, decay=s["ema"]) if main_rank else None
    if main_rank:
        log(f"model {spec.title}: trained parameters "
            + ", ".join(f"{g['name']} {sum(p.numel() for p in g['params']) / 1e6:.1f} M (lr {g['lr']:g})" for g in groups))

    # ---- data
    over, variant = s["overfit"], s["variant"]
    ds = TrainPhotos(cfg, seed=s["seed"], zoom=tuple(s["zoom"]), jitter=s["jitter"], limit=over or s["train_limit"],
                     he_twice=not over, augment=not over, variant=variant)
    if over:
        ds.order = ds.order * max(1, 200 // len(ds.order))               # about 200 photos per epoch
        val = WholeImages(cfg, "train", limit=over, variant=variant)
    else:
        val = WholeImages(cfg, "val", limit=s["val_limit"], variant=variant)
    gt = ge.load_gt(val.gt_path) if main_rank else None
    val_ids = [val.meta(i)["id"] for i in range(len(val))]
    val_part = torch.utils.data.Subset(val, [i for i in range(len(val)) if i % world == rank])
    sampler = RankSampler(ds, rank, world, s["accum"], s["group_chunk"])
    dl = torch.utils.data.DataLoader(ds, batch_size=1, sampler=sampler, num_workers=s["workers"], collate_fn=passthrough,
                                     persistent_workers=s["workers"] > 0, prefetch_factor=4 if s["workers"] else None)
    steps_per_epoch = len(sampler.groups())
    total, warm = s["epochs"] * steps_per_epoch, int(s["warmup_epochs"] * steps_per_epoch)
    if main_rank:
        log(f"data: image set {variant} ({ds.base.root}); {len(ds.base)} training photos ({len(ds)} per epoch" + ("" if over else ", H&E twice")
            + f"), {len(val)} validation photos" + (" = the training photos (overfit test)" if over else "")
            + f"; {steps_per_epoch} optimizer steps per epoch of {s['accum']} photos"
            + (f"; {world} GPUs, {share} photo(s) each per step" if world > 1 else ""))

    # ---- resume
    start, step, best, stopped = 0, 0, {"selection": -1.0, "epoch": -1}, None
    if resume:
        ck = torch.load(run_dir / "weights" / "last.pt", map_location="cpu", weights_only=False)
        model.load_trainable(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, step, best, stopped = ck["epoch"] + 1, ck["step"], ck["best"], ck.get("stopped")
        if main_rank:
            ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
            ema.updates = ck["ema_updates"]
            # a run cut off after an epoch was logged but before its weights were saved repeats that epoch: drop its rows
            # (rewritten through a temporary file, so a second cut cannot leave half a file; lines cut in half are dropped)
            hf, vf = run_dir / "history.csv", run_dir / "val.jsonl"
            if hf.is_file():
                rows = [r for r in hf.read_text().splitlines() if r.strip()]
                keep = rows[:1] + [r for r in rows[1:] if r.split(",")[0].isdigit() and int(r.split(",")[0]) <= start]
                replace_text(hf, "\n".join(keep) + "\n" if keep else "")
            if vf.is_file():
                lines = []
                for ln in vf.read_text().splitlines():
                    try:
                        if json.loads(ln)["epoch"] <= start:
                            lines.append(ln)
                    except (ValueError, KeyError):
                        pass
                replace_text(vf, "".join(ln + "\n" for ln in lines))
            # weights/best.pt is written before weights/last.pt: a run cut between the two has a best.pt that last.pt does not
            # know of. best.pt is a real validated model, so it stays the best until a later validation beats it.
            bf = run_dir / "weights" / "best.pt"
            if bf.is_file():
                b = torch.load(bf, map_location="cpu", weights_only=False)
                if b.get("brief") and b["brief"]["selection"] > best["selection"]:
                    log(f"weights/best.pt (epoch {b['epoch'] + 1}, selection {b['brief']['selection']:.4f}) is newer than the saved state: kept as the best so far")
                    best = {"selection": b["brief"]["selection"], "epoch": b["epoch"], "brief": b["brief"]}
                del b
            log(f"resumed after epoch {start}: optimizer step {step}, " + (f"best selection {best['selection']:.4f} after epoch {best['epoch'] + 1}"
                                                                            if best["epoch"] >= 0 else "no validation yet")
                + (f"; training had already ended ({stopped})" if stopped else ""))

    hist = run_dir / "history.csv"
    tmp = run_dir / "tmp"
    stop_reason = stopped
    for epoch in range(start, s["epochs"] if not stopped else start):
        model.train()
        sampler.epoch = epoch
        t0, n_seen, skipped, oom, bad = time.time(), 0, 0, 0, 0
        sums = {}
        torch.cuda.reset_peak_memory_stats(device) if device != "cpu" else None
        opt.zero_grad(set_to_none=True)
        pending = valid = 0
        for i, it in enumerate(dl):
            tg = it["target"]
            if len(tg["labels"]) == 0:
                skipped += 1
            else:
                img = loss = None
                try:
                    img = it["image"].to(device, non_blocking=True)
                    tg = {k: v.to(device, non_blocking=True) for k, v in tg.items()}
                    loss, parts = model(img, tg)
                    if torch.isfinite(loss):
                        loss.backward()
                        valid += 1
                        n_seen += 1
                        for k, v in {"loss": float(loss), **parts}.items():
                            sums[k] = sums.get(k, 0.0) + v
                    else:
                        bad += 1
                        log(f"  rank {rank}: loss {float(loss)} on {it['uid']} (epoch {epoch + 1}): photo skipped")
                        if bad > 20:
                            raise FloatingPointError("more than 20 photos gave a non-finite loss in one epoch")
                except torch.cuda.OutOfMemoryError:
                    oom += 1
                    log(f"  rank {rank}: out of GPU memory on {it['uid']} ({tuple(it['image'].shape[-2:])} px, {len(it['target']['labels'])} objects): photo skipped")
                    opt.zero_grad(set_to_none=True)                  # this GPU contributes nothing to this step
                    valid = 0
                    img = tg = loss = None
                    torch.cuda.empty_cache()
                    if oom > 20:
                        raise RuntimeError("more than 20 photos did not fit into GPU memory in one epoch")
            pending += 1
            if pending == share:                                     # this GPU's part of the step is done
                n = sync.grads(params, valid)
                if n:
                    f = lr_factor(step, total, warm)
                    for g in opt.param_groups:
                        g["lr"] = g["base_lr"] * f
                    if s["clip"]:
                        torch.nn.utils.clip_grad_norm_(params, s["clip"])
                    opt.step()
                    if main_rank:
                        ema.update(model)
                opt.zero_grad(set_to_none=True)
                step += 1
                pending = valid = 0
                done = (i + 1) // share
                if main_rank and epoch == start and done in (25, 125):
                    log(f"  epoch {epoch + 1}: {done} steps, {(time.time() - t0) / done:.2f} s per step of {s['accum']} photos, loss {sums.get('loss', 0) / max(1, n_seen):.3f}")
        secs = time.time() - t0
        keys = sorted(sums)
        tot = sync.total([n_seen, skipped, oom, bad] + [sums[k] for k in keys])
        peak = sync.largest(torch.cuda.max_memory_allocated(device) / 1e9 if device != "cpu" else 0.0)
        drift = sync.params_from_rank0(params)                           # are the GPUs' copies of the weights still identical?
        if main_rank:
            if world > 1 and drift > 0:
                log(f"  note: the GPUs' copies of the weights differed by up to {drift:.2e} after epoch {epoch + 1}; set equal to rank 0")
            n_all = max(1.0, tot[0])
            row = {"epoch": epoch + 1, "lr": max(g["lr"] for g in opt.param_groups), "seconds": round(secs, 1), "gpus": world, "photos": int(tot[0]), "skipped_empty": int(tot[1]),
                   "skipped_oom": int(tot[2]), "skipped_nonfinite": int(tot[3]), "gpu_peak_gb": round(peak, 2), "rank_drift": drift,
                   **{k: round(v / n_all, 5) for k, v in zip(keys, tot[4:])}}
            new = not hist.is_file()
            with open(hist, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")   # plain line ends: shell tools read this file
                if new:
                    w.writeheader()
                w.writerow(row)
            meta = ("epoch", "lr", "seconds", "gpus", "photos", "skipped_empty", "skipped_oom", "skipped_nonfinite", "gpu_peak_gb", "rank_drift", "loss")
            log(f"epoch {epoch + 1}/{s['epochs']}: loss {row.get('loss', float('nan')):.4f} (" + ", ".join(f"{k} {v:.3f}" for k, v in row.items() if k not in meta)
                + f"), {secs / 60:.1f} min, lr {row['lr']:.2e}, GPU {row['gpu_peak_gb']} GB"
                + (f", {int(tot[2])} photos skipped (memory)" if tot[2] else "") + (f", {int(tot[3])} skipped (non-finite loss)" if tot[3] else ""))

        # ---- validation with the averaged weights (every GPU predicts its share of the photos)
        last_epoch = epoch + 1 == s["epochs"]
        if (epoch + 1) % s["val_every"] == 0 or last_epoch:
            tv = time.time()
            if main_rank:
                ema.swap(model)                                          # rank 0: averaged weights in, raw weights parked
            sync.params_from_rank0(params)                               # every GPU gets the averaged weights
            dets = predict_photos(model, val_part, device, workers=min(8, s["workers"]))
            tmp.mkdir(exist_ok=True)
            (tmp / f"val_rank{rank}.json").write_text(json.dumps(dets))
            sync.barrier()
            if main_rank:
                dets = [d for r in range(world) for d in json.loads((tmp / f"val_rank{r}.json").read_text())]
                m = score_dets(gt, dets, val_ids, nb=1)
                b = brief(m)
                rec = {"epoch": epoch + 1, **b, "seconds": round(time.time() - tv, 1), "time": now()}
                with open(run_dir / "val.jsonl", "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                improved = b["selection"] > best["selection"]
                if improved:
                    best = {"selection": b["selection"], "epoch": epoch, "brief": b}
                    save_atomic({"model": cpu_state(model.trainable_state()), "epoch": epoch, "brief": b, "settings": s}, run_dir / "weights" / "best.pt")
                if (epoch + 1) % s["save_every"] == 0:
                    save_atomic({"model": cpu_state(model.trainable_state()), "epoch": epoch, "settings": s}, run_dir / "weights" / f"epoch_{epoch + 1:03d}.pt")
                ema.swap(model)                                          # rank 0: raw weights back
            sync.params_from_rank0(params)                               # every GPU back to the raw weights
            if main_rank:
                f3 = lambda v: "–" if v is None or v != v else f"{v:.3f}"  # noqa: E731
                log(f"  validation after epoch {epoch + 1}: selection {b['selection']:.4f} (mask {f3(b['mask_all'])} + box {f3(b['box_all'])}), "
                    f"primary H&E crypt {f3(b['primary'])}, crypt ileum / colon / IHC {f3(b.get('crypt_he_ileum'))} / {f3(b.get('crypt_he_colon'))} / "
                    f"{f3(b.get('crypt_ihc'))}, {b['n_detections']:,} instances, {rec['seconds']:.0f} s" + ("  <- best so far" if improved else ""))
        elif main_rank and (epoch + 1) % s["save_every"] == 0:
            ema.swap(model)
            try:
                save_atomic({"model": cpu_state(model.trainable_state()), "epoch": epoch, "settings": s}, run_dir / "weights" / f"epoch_{epoch + 1:03d}.pt")
            finally:
                ema.swap(model)
        if main_rank:
            if not s["fixed_epochs"] and best["epoch"] >= 0 and epoch - best["epoch"] >= s["patience"]:
                stop_reason = f"early stopping: no better validation for {s['patience']} epochs (best after epoch {best['epoch'] + 1})"
            elif last_epoch:
                stop_reason = f"all {s['epochs']} epochs done"
            save_atomic({"model": cpu_state(model.trainable_state()), "ema": cpu_state(ema.shadow), "ema_updates": ema.updates, "opt": opt.state_dict(),
                         "epoch": epoch, "step": step, "best": best, "settings": s, "drift": drift, "stopped": stop_reason}, run_dir / "weights" / "last.pt")
            set_status(run_dir, f"RUNNING epoch {epoch + 1}/{s['epochs']}, best selection {best['selection']:.4f} at epoch {best['epoch'] + 1}")
        if sync.flag(1 if stop_reason else 0):
            break
    if main_rank:
        log(stop_reason or f"all {s['epochs']} epochs done")
        log(f"best: selection {best['selection']:.4f} after epoch {best['epoch'] + 1}; weights/best.pt holds the averaged weights of that epoch")
    return best, stop_reason


def watch_children(children, run_dir, log):
    """rank 0: if another GPU's process dies, the collective operations would wait for ever: stop the run instead.
    A process that was ended from outside (signal 15 or 9: the time of the GPU node ended, the run was stopped by hand, or
    the system killed it for memory) is not marked as a failure of the run: STATUS stays RUNNING, so the run is
    continued by the next start. A process that ended with an error of its own marks the run FAILED."""
    def loop():
        while True:
            time.sleep(2)
            for r, p in children:
                code = p.poll()
                if code not in (None, 0):
                    if code in (-signal.SIGTERM, -signal.SIGKILL):
                        log(f"the process of rank {r} was ended from outside (signal {-code}): the run stops here and can be resumed (STATUS stays RUNNING)")
                    else:
                        log(f"FAILED: the process of rank {r} ended with code {code} (see logs/rank{r}.log); the run stops")
                        set_status(run_dir, "FAILED")
                    for _, q in children:
                        if q.poll() is None:
                            q.kill()
                    os._exit(1)
    threading.Thread(target=loop, daemon=True).start()


def finish(spec, run_dir, s, devices, log):
    """After training: the averaged-weights file, the full scoring (spread over the devices), summary.json, STATUS.
    Every step skips what is already there, so it can be repeated when it was cut off."""
    set_status(run_dir, "EVALUATING")
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["PYTHONPATH"] = f"{SRC}{os.pathsep}{SRC / 'models'}" + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    r1 = subprocess.run([sys.executable, "-m", spec.module("average_checkpoints"), "--run", str(run_dir), "--first-epoch", str(s["avg_first_epoch"])], env=env)
    log(f"averaged-weights file: exit code {r1.returncode}")
    r2 = subprocess.run([sys.executable, "-m", spec.module("evaluate"), "--run", str(run_dir), "--checkpoints", "--devices", ",".join(devices)], env=env)
    log(f"scoring finished with exit code {r2.returncode}: {run_dir / 'eval' / 'summary.md'}")
    ok = r1.returncode == 0 and r2.returncode == 0
    last = torch.load(run_dir / "weights" / "last.pt", map_location="cpu", weights_only=False)
    out = {"model": spec.title, "run": run_dir.name, "image_set": s["variant"], "epochs_run": last["epoch"] + 1, "best_epoch": last["best"]["epoch"] + 1,
           "best_selection": last["best"]["selection"], "ended": last.get("stopped"), "scoring_ok": ok, "written": now()}
    for name in ("best", "last"):
        mf = run_dir / "eval" / name / "metrics.json"
        if mf.is_file():
            out[f"{name}_primary"] = json.loads(mf.read_text()).get("primary", {}).get("value")
    write_json(run_dir / "summary.json", out)
    set_status(run_dir, "DONE" if ok else "FAILED_EVAL")
    log("STATUS " + ("DONE" if ok else "FAILED_EVAL"))
    return ok


def main(spec, doc=None):
    cfg, D = spec.cfg, spec.cfg["defaults"]
    ap = argparse.ArgumentParser(description=(doc or "") + "\n\n" + __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=VARIANTS, default=D["variant"], help="image set: raw RGB, or the IHC-normalized photos (reinhard_ihc)")
    ap.add_argument("--epochs", type=int, default=D["epochs"])
    ap.add_argument("--patience", type=int, default=D["patience"])
    ap.add_argument("--fixed-epochs", action="store_true", help="no early stopping")
    ap.add_argument("--val-every", type=int, default=D["val_every"])
    ap.add_argument("--save-every", type=int, default=D["save_every"])
    ap.add_argument("--avg-first-epoch", type=int, default=D["avg_first_epoch"], help="the averaged-weights file uses the saved epoch files from this epoch on")
    ap.add_argument("--accum", type=int, default=D["accum"], help="photos per optimizer step (shared by the GPUs of --devices)")
    ap.add_argument("--group-chunk", type=int, default=D["group_chunk"], help="photos of a step are of similar size within chunks of this many photos")
    ap.add_argument("--lr", type=float, default=D["lr"])
    ap.add_argument("--weight-decay", type=float, default=D["weight_decay"])
    ap.add_argument("--backbone-mult", type=float, default=D["backbone_mult"])
    ap.add_argument("--warmup-epochs", type=float, default=D["warmup_epochs"])
    ap.add_argument("--ema", type=float, default=D["ema"])
    ap.add_argument("--clip", type=float, default=D["clip"], help="gradient-norm clip (0 = none)")
    ap.add_argument("--zoom", type=float, nargs=2, default=D["zoom"])
    ap.add_argument("--jitter", type=float, default=D["jitter"])
    ap.add_argument("--seed", type=int, default=D["seed"])
    ap.add_argument("--train-limit", type=int)
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--overfit", type=int, help="wiring test on N training photos (no augmentation; validated on the same photos)")
    ap.add_argument("--workers", type=int, default=D["workers"], help="data-loader workers per GPU")
    ap.add_argument("--device", default="0", help="one GPU id, or cpu")
    ap.add_argument("--devices", help="several GPU ids for ONE run, e.g. 0,1,2,3 (then --device is ignored); cpu,cpu = the same "
                                      "several-process code without a GPU (tests only)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--run-dir", help="run folder to use for a new run (run.sh creates it, so that console.log and PID lie in it)")
    ap.add_argument("--resume", help="run folder to continue (its settings are used; only --device / --devices are read)")
    ap.add_argument("--finish", help="run folder whose training has ended: make the averaged file and score it (nothing is trained)")
    ap.add_argument("--no-eval", action="store_true", help="no averaged file and no scoring when training ends")
    ap.add_argument("--name-only", action="store_true", help="print the run-folder name (without the time stamp) these options give, and stop")
    ap.add_argument("--_rank", type=int, default=0, help=argparse.SUPPRESS)       # internal: the other GPUs' processes
    ap.add_argument("--_port", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--_run-dir", help=argparse.SUPPRESS)
    a = ap.parse_args()
    name = f"{spec.arch}_{a.variant}" + ("_overfit%d" % a.overfit if a.overfit else "") + (f"_{a.tag}" if a.tag else "")
    if a.name_only:
        print(name)
        return
    gpus = (a.devices or a.device).split(",")
    world, rank = len(gpus), a._rank
    on_cpu = all(g == "cpu" for g in gpus)
    if "cpu" in gpus and not on_cpu:
        raise SystemExit("--devices: GPU ids, or cpu for every process (tests)")
    if world > 1 and not on_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[rank]                 # before CUDA starts: this process sees its GPU as cuda:0
        device = "cuda:0"
    else:
        device = "cpu" if on_cpu else f"cuda:{gpus[0]}"
    backend = "gloo" if on_cpu else "nccl"                              # several processes without a GPU: tests of this code path
    runs = Path(cfg["paths"]["runs"])

    if rank > 0:                                                        # ---- one of the other GPUs' processes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)               # end with rank 0 (PR_SET_PDEATHSIG)
        run_dir = Path(a._run_dir)
        s = yaml.safe_load((run_dir / "run_config.yaml").read_text())["settings"]
        log = Log()
        dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{a._port}", rank=rank, world_size=world, timeout=datetime.timedelta(minutes=30))
        try:
            train(spec, s, run_dir, log, device, bool(a.resume), rank, world)
            log(f"rank {rank} done")
        except BaseException:
            log(f"rank {rank} FAILED\n" + traceback.format_exc())
            raise
        return

    old = a.resume or a.finish
    if old:
        run_dir = Path(old).resolve()
        if run_dir.parent != runs.resolve():
            raise SystemExit(f"--resume / --finish must name a run folder directly below {runs}")
        if not (run_dir / "weights" / "last.pt").is_file():
            raise SystemExit(f"{run_dir}: no weights/last.pt")
        s = yaml.safe_load((run_dir / "run_config.yaml").read_text())["settings"]
    else:
        s = {k: getattr(a, k) for k in TRAIN_KEYS}
        s["zoom"] = [float(z) for z in s["zoom"]]
        s["model"] = dict(cfg.get("model") or {})                       # the model's own settings (config.yaml), kept with the run
        run_dir = Path(a.run_dir).resolve() if a.run_dir else runs / f"{name}_{stamp()}"
        if run_dir.parent != runs.resolve():
            raise SystemExit(f"--run-dir must be a folder directly below {runs}")
        if (run_dir / "run_config.yaml").exists():
            raise SystemExit(f"{run_dir} already holds a run: use --resume")
        run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / "run.log")
    (run_dir / "process").write_text(f"{socket.gethostname()} {os.getpid()} {now()} devices {','.join(gpus)}\n")   # who works on this run
    if a.finish:
        log(f"=== finish: {' '.join(sys.argv)}")
        sys.exit(0 if finish(spec, run_dir, s, gpus, log) else 1)
    set_status(run_dir, "RUNNING")
    children, trained = [], False
    try:
        if not a.resume:
            gt = gt_file(cfg, "val")
            (run_dir / "run_config.yaml").write_text(yaml.safe_dump({
                "stage": "train", "method": spec.name, "model": spec.title, "arch": spec.arch, "launch_gpus": world, "settings": s,
                "weights": cfg.get("weights"),
                "data": {"image_set": s["variant"], "root": str(image_root(cfg, s["variant"])), "val_json": str(gt), "val_json_sha256": sha256(gt),
                         "train_json_sha256": sha256(gt.parent / "train.json")},
                "command": " ".join(sys.argv), "code_sha256": code_sha256(cfg), "started": now()}, sort_keys=False))
            write_versions(run_dir / "versions.txt", gpus)
        else:
            log(f"=== resume: {' '.join(sys.argv)}")
            write_versions(run_dir / f"versions_resume_{stamp()}.txt", gpus)
        if world > 1:
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()
            (run_dir / "logs").mkdir(exist_ok=True)
            env = {**os.environ, "PYTHONPATH": f"{SRC}{os.pathsep}{SRC / 'models'}" + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")}
            for r in range(1, world):
                cmd = [sys.executable, "-m", spec.module("train"), "--_rank", str(r), "--_port", str(port), "--_run-dir", str(run_dir), "--devices", ",".join(gpus)]
                cmd += ["--resume", str(run_dir)] if a.resume else []
                fh = open(run_dir / "logs" / f"rank{r}.log", "a")
                children.append((r, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env={**env, "CUDA_VISIBLE_DEVICES": "" if on_cpu else gpus[r]})))
            watch_children(children, run_dir, log)
            dist.init_process_group(backend, init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=world, timeout=datetime.timedelta(minutes=30))
            log(f"one run on {world} " + ("processes without a GPU (test)" if on_cpu else f"GPUs ({', '.join(gpus)})")
                + ": every GPU has its own process; gradients are averaged at every step")
        train(spec, s, run_dir, log, device, bool(a.resume), 0, world)
        trained = True                                              # from here on only the averaged file and the scoring are missing
        for r, p in children:
            try:
                p.wait(timeout=600)
            except subprocess.TimeoutExpired:
                log(f"the process of rank {r} did not end by itself after training: ended")
                p.kill()
        if a.no_eval:
            set_status(run_dir, "DONE")
            log("STATUS DONE (training only: --no-eval)")
        else:
            if device != "cpu":
                torch.cuda.empty_cache()
            finish(spec, run_dir, s, gpus, log)
    except BaseException:
        # an error after training has ended leaves a run that only needs `--finish`: FAILED_EVAL, not FAILED
        word = "FAILED_EVAL" if trained else "FAILED"
        log(word + "\n" + traceback.format_exc())
        set_status(run_dir, word)
        for _, p in children:
            if p.poll() is None:
                p.kill()
        raise
