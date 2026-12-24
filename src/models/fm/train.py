#!/usr/bin/env python
"""Train one instance model on whole photos of protocol v3.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/train.py --encoder hibou_l --tile 448 --head mask2former --device 0 --tag s0 --seed 0
  $PY src/models/fm/train.py --encoder hibou_l --tile 448 --um-coarse 1.0 --head mask2former --devices 0,1,2,3 \\
                         --epochs 100 --patience 30 --tag s0          two encoder scales, ONE run on four GPUs
  $PY src/models/fm/train.py --control r50 --device 2 --tag s0            controls without a foundation model
  $PY src/models/fm/train.py --resume runs/fm/v3/<encoder>/<run folder> --device 0  (or --devices 0,1,2,3) continue from weights/last.pt
  ... --overfit 8 --epochs 12        wiring test: train and validate on the same 8 training photos, no augmentation
  ... --fixed-epochs --epochs 40     tiling study: no early stopping
  ... --variant reinhard_ihc         another image set of the same photos (default raw RGB); scoring reads the same set
  Fine-tuning the encoder with LoRA, as a second stage that starts from a finished run's weights:
  $PY src/models/fm/train.py --encoder hibou_l --tile 448 --um-coarse 1.0 --head mask2former --devices 0,1,2,3 \
        --lora-rank 16 --lora-alpha 16 --lora-dropout 0.1 --enc-lr 1e-4 --lr 1e-5 --init-from runs/fm/v3/hibou_l/<frozen run>/weights/best.pt \
        --epochs 40 --patience 15 --save-every 5 --avg-first-epoch 1 --tag s0

Rule of a run: up to --epochs, early stopping with --patience (defaults 200 / 50;
the two-scale models were trained with 100 / 30). The validation photos are scored every --val-every 5 epochs with the averaged weights (EMA);
selection score = mask AP50:95 + box AP50:95 over all validation photos (engine.py). Training stops when the best
validation lies `patience` epochs back. AdamW, warm-up, polynomial decay over --epochs. Encoder frozen, or (--lora-rank)
its pretrained weights frozen and LoRA matrices in every block trained at --enc-lr. H&E photos twice per epoch; flips,
quarter turns, zoom +-20 %, brightness / contrast +-10 %.

One optimizer step = --accum 4 photos of similar size (data.TrainPhotos.epoch_groups). On one GPU they are processed
one after another and their gradients added; with --devices each GPU takes its share of the step (4 GPUs: one photo
each) and the gradients are averaged over the GPUs, so the recipe and the number of steps per epoch are the same and
only the wall-clock time changes. Every GPU runs its own process with its own copy of the model; rank 0 keeps the
averaged weights, writes all files and scores; validation photos are split over the GPUs.

Run folder runs/fm/v3/<encoder>/<model>[_tag]_<stamp>/ (one folder per encoder, controls/ for runs without
one; run info only, no code): STATUS, run.log, run_config.yaml, versions.txt,
history.csv (one row per epoch), val.jsonl (one line per validation), weights/last.pt (resume), weights/best.pt
(averaged weights of the best validation), weights/epoch_XXX.pt (averaged weights, every --save-every 10th epoch),
logs/rank<k>.log (the other GPUs' processes). When training ends, average_checkpoints.py writes one file with the
weights of the saved epoch files averaged (weights/avg_epoch<a>-<b>.pt), and evaluate.py scores best, last, every
saved epoch file and the averaged file with the full evaluator (eval/, eval/summary.md).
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

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, data, encoders, stitch, model, engine
from common import Log, code_sha256, hf_env, load_config, now, run_folder, run_group, set_status, sha256, stamp, write_versions
from data import VARIANTS, TrainPhotos, WholeImages, image_root, passthrough
from engine import EMA, MODEL_KEYS, brief, build_model, cpu_state, gt_file, model_name, predict_photos, save_atomic, score_dets
from genest import evaluation as ge

CFG = load_config()
TRAIN_KEYS = ("epochs", "patience", "val_every", "accum", "group_chunk", "lr", "weight_decay", "backbone_mult", "warmup_epochs", "ema", "clip",
              "debias", "seed", "train_limit", "val_limit", "overfit", "fixed_epochs", "zoom", "jitter", "save_every", "workers",
              "variant", "enc_lr", "init_from", "avg_first_epoch", "layer_decay", "train_all")
# settings that early runs do not hold, with the value that reproduces them
OLDER_RUNS = {"group_chunk": 64, "variant": "raw", "lora_rank": 0, "lora_alpha": None, "lora_dropout": None, "enc_chunk": 16, "enc_lr": None,
              "init_from": None, "avg_first_epoch": 20, "um_dec": 1.0, "unfreeze_from": 0, "layer_decay": 1.0, "adapter": "light", "train_all": False}
INIT_MUST_MATCH = ("encoder", "tile", "head", "layers", "um_enc", "um_coarse", "no_tokens", "no_stem", "m2f_init", "control", "mask_size", "um_dec", "adapter")


def stored_settings(run_dir):
    s = yaml.safe_load((Path(run_dir) / "run_config.yaml").read_text())["settings"]
    for k, v in OLDER_RUNS.items():
        s.setdefault(k, v)
    return s


def load_init(model, s, log=None):
    """Second training stage: the trained weights of another run's file go into the model (adapter and head); the
    encoder's own trained weights (LoRA) are not in such a file and keep their start values (zero effect)."""
    f = Path(s["init_from"])
    ck = torch.load(f, map_location="cpu", weights_only=False)
    theirs = ck.get("settings") or {}
    diff = {k: (theirs.get(k), s.get(k)) for k in INIT_MUST_MATCH if k in theirs and theirs.get(k) != s.get(k)}
    if diff:
        raise SystemExit(f"--init-from {f}: that model differs from this run's (theirs, ours): {diff}")
    kept = model.load_trainable(ck["model"], init=True)
    if log:
        log(f"start weights: {len(ck['model'])} tensors (adapter and head) from {f} (epoch {ck['epoch'] + 1 if ck.get('epoch') is not None else 'averaged'}); "
            + (f"{len(kept)} tensors of the encoder keep their start values (LoRA: no effect yet; unfrozen blocks: the pretrained weights)"
               if kept else "nothing else is trained"))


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
        self.bad_steps = 0                      # optimizer steps left out because a gradient was not finite (this process's count)

    def grads(self, params, valid):
        """Average the gradients of one optimizer step over all its valid photos (this GPU's and the others').
        -> number of valid photos of the step; 0 = no step. Every GPU must call this once per step.
        A gradient that is not finite on any GPU leaves the step out on every GPU (they all see the same summed
        tensor): one such value would otherwise turn every weight into NaN at the next clip and step."""
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params]
                         + [torch.tensor([float(valid)], device=self.device)])
        if self.world > 1:
            dist.all_reduce(flat)
        if not bool(torch.isfinite(flat).all()):
            self.bad_steps += 1
            return 0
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


def lr_factor(step, total, warm):
    if step < warm:
        return (step + 1) / warm
    return max(0.01, (1 - (step - warm) / max(1, total - warm)) ** 0.9)


def train(s, run_dir, log, device, resume, rank=0, world=1):
    main_rank = rank == 0
    sync = Sync(world, device)
    torch.manual_seed(s["seed"])
    np.random.seed(s["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if s["accum"] % world:
        raise SystemExit(f"--accum {s['accum']} photos per step cannot be shared equally by {world} GPUs")
    share = s["accum"] // world
    model = build_model(CFG, s).to(device)
    if s["init_from"] and not resume:
        load_init(model, s, log if main_rank else None)
    groups = model.param_groups(s["lr"], s["weight_decay"], s["backbone_mult"], s["enc_lr"], s["layer_decay"])
    for g in groups:
        g["base_lr"] = g["lr"]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    params = [p for g in groups for p in g["params"]]
    sync.params_from_rank0(params)                                      # identical start on every GPU
    ema = EMA(model, decay=s["ema"]) if main_rank else None
    if main_rank:
        lora = model.enc.lora if model.enc is not None else None
        tuned = model.enc.tuned if model.enc is not None else None
        per_block = [g for g in groups if g["name"].startswith("encoder_b")]        # layer decay: one group per block, shown as one entry
        shown = [f"{g['name']} {sum(p.numel() for p in g['params']) / 1e6:.2f} M (lr {g['lr']:g})" for g in groups if not g["name"].startswith("encoder_b")]      # by name: comparing the groups themselves would compare tensors
        if per_block:
            shown.append(f"encoder, one group per block {sum(p.numel() for g in per_block for p in g['params']) / 1e6:.2f} M "
                         f"(lr {min(g['lr'] for g in per_block):.2e} at the first trained block to {max(g['lr'] for g in per_block):.2e} at the last, x {s['layer_decay']:g} per block)")
        log(f"model {model_name(s)}: trained parameters " + ", ".join(shown)
            + ((f"; encoder {s['encoder']}: pretrained weights frozen, LoRA rank {lora['rank']} (alpha {lora['alpha']:g}, dropout {lora['dropout']:g}) in "
                f"{lora['layers']} layers ({', '.join(lora['targets'])} of every block) = {lora['weights']:,} trained weights, {model.grad_chunk} tiles per encoder segment"
                if lora else f"; encoder {s['encoder']}: blocks {tuned['first']} to {model.enc.depth} trained ({tuned['weights']:,} weights; embeddings and the "
                f"final norm frozen), {model.grad_chunk} tiles per encoder segment" if tuned else f"; encoder {s['encoder']} frozen") + f", token layers {model.layers}"
               + (f", two encoder scales ({s['um_enc']:g} and {s['um_coarse']:g} µm/px)" if s.get("um_coarse") else f", encoder at {s['um_enc']:g} µm/px")
               if not s["control"] else "; no foundation model")
            + (f"; decoder grid at {s['um_dec']:g} µm/px (mask cells of {4 * s['um_dec']:g} µm)" if s["um_dec"] != 1.0 else ""))

    # ---- data
    over = s["overfit"]
    ds = TrainPhotos(CFG, seed=s["seed"], zoom=tuple(s["zoom"]), jitter=s["jitter"], limit=over or s["train_limit"],
                     he_twice=not over, augment=not over, variant=s["variant"], dec_scale=0.5 if s["um_dec"] == 1.0 else 1.0,
                     split="train+val" if s.get("train_all") and not over else "train")
    if over:
        ds.order = ds.order * max(1, 200 // len(ds.order))               # about 200 photos per epoch
        val = WholeImages(CFG, "train", limit=over, variant=s["variant"])
        gt = ge.load_gt(gt_file(CFG, "train")) if main_rank else None
    else:
        val = WholeImages(CFG, "val", limit=s["val_limit"], variant=s["variant"])
        gt = ge.load_gt(gt_file(CFG, "val")) if main_rank else None
    val_ids = [val.meta(i)["id"] for i in range(len(val))]
    val_part = torch.utils.data.Subset(val, [i for i in range(len(val)) if i % world == rank])
    sampler = RankSampler(ds, rank, world, s["accum"], s["group_chunk"])
    dl = torch.utils.data.DataLoader(ds, batch_size=1, sampler=sampler, num_workers=s["workers"], collate_fn=passthrough,
                                     persistent_workers=s["workers"] > 0, prefetch_factor=4 if s["workers"] else None)
    steps_per_epoch = len(sampler.groups())
    total, warm = s["epochs"] * steps_per_epoch, int(s["warmup_epochs"] * steps_per_epoch)
    if main_rank:
        log(f"data: image set {s['variant']} ({ds.base.root}); {len(ds.base)} training photos ({len(ds)} per epoch" + ("" if over else ", H&E twice") + f"), {len(val)} validation photos"
            + (" = the training photos (overfit test)" if over else "")
            + (" (ALSO IN THE TRAINING SET: no photo is held out, the validation numbers of this run are not a validation)" if s.get("train_all") else "")
            + f"; {steps_per_epoch} optimizer steps per epoch of {s['accum']} photos"
            + (f"; {world} GPUs, {share} photo(s) each per step" if world > 1 else ""))

    # ---- position debiasing (optional)
    if s["debias"] and not s["control"]:
        tf = run_dir / "weights" / "template.pt"
        if main_rank and not tf.is_file():
            sub = WholeImages(CFG, "train", limit=150, variant=s["variant"])
            n = model.set_template((sub[i]["image"].to(device) for i in range(len(sub))), generator=torch.Generator().manual_seed(s["seed"]))
            if model.template is None:
                raise SystemExit("position debiasing asked for, but no training photo holds a complete encoder tile")
            save_atomic([t.cpu() for t in model.template], tf)
            log(f"position template from {n} complete tiles of {len(sub)} training photos")
        sync.barrier()
        model.template = [t.to(device) for t in torch.load(tf, map_location="cpu", weights_only=True)]

    # ---- resume
    start, step, best = 0, 0, {"selection": -1.0, "epoch": -1}
    if resume:
        ck = torch.load(run_dir / "weights" / "last.pt", map_location="cpu", weights_only=False)
        model.load_trainable(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        if main_rank:
            ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
            ema.updates = ck["ema_updates"]
            # a run cut off after an epoch was logged but before its weights were saved repeats that epoch: drop its rows
            hf, vf = run_dir / "history.csv", run_dir / "val.jsonl"
            if hf.is_file():
                rows = hf.read_text().splitlines()
                hf.write_text("\n".join([rows[0]] + [r for r in rows[1:] if int(r.split(",")[0]) <= start]) + "\n")
            if vf.is_file():
                vf.write_text("".join(ln + "\n" for ln in vf.read_text().splitlines() if json.loads(ln)["epoch"] <= start))
            log(f"resumed after epoch {start}: optimizer step {step}, " + (f"best selection {best['selection']:.4f} after epoch {best['epoch'] + 1}"
                                                                            if best["epoch"] >= 0 else "no validation yet"))

    hist = run_dir / "history.csv"
    tmp = run_dir / "tmp"
    stop_reason = None
    for epoch in range(start, s["epochs"]):
        model.train()
        sampler.epoch = epoch
        gen = torch.Generator().manual_seed(s["seed"] * 1_000_003 + epoch * 64 + rank)
        t0, n_seen, skipped, oom, bad = time.time(), 0, 0, 0, 0
        bad_before = sync.bad_steps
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
                    loss, parts = model(img, tg, generator=gen)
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
                if sync.bad_steps - bad_before > 20:
                    raise FloatingPointError("more than 20 optimizer steps of one epoch had a gradient that was not finite")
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
            if sync.bad_steps > bad_before:
                log(f"  note: {sync.bad_steps - bad_before} optimizer step(s) of epoch {epoch + 1} were left out: a gradient was not finite")
            if world > 1 and drift > 0:
                log(f"  note: the GPUs' copies of the weights differed by up to {drift:.2e} after epoch {epoch + 1}; set equal to rank 0")
            n_all = max(1.0, tot[0])
            row = {"epoch": epoch + 1, "lr": opt.param_groups[0]["lr"], "seconds": round(secs, 1), "gpus": world, "photos": int(tot[0]), "skipped_empty": int(tot[1]),
                   "skipped_oom": int(tot[2]), "skipped_nonfinite": int(tot[3]), "gpu_peak_gb": round(peak, 2), "rank_drift": drift,
                   **{k: round(v / n_all, 5) for k, v in zip(keys, tot[4:])}}
            new = not hist.is_file()
            with open(hist, "a", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(row))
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
                    save_atomic({"model": cpu_state(model.trainable_state()), "epoch": epoch, "brief": b, "settings": s,
                                 "template": None if model.template is None else [t.cpu() for t in model.template]}, run_dir / "weights" / "best.pt")
                if (epoch + 1) % s["save_every"] == 0:
                    save_atomic({"model": cpu_state(model.trainable_state()), "epoch": epoch, "settings": s,
                                 "template": None if model.template is None else [t.cpu() for t in model.template]},
                                run_dir / "weights" / f"epoch_{epoch + 1:03d}.pt")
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
                save_atomic({"model": cpu_state(model.trainable_state()), "epoch": epoch, "settings": s,
                             "template": None if model.template is None else [t.cpu() for t in model.template]},
                            run_dir / "weights" / f"epoch_{epoch + 1:03d}.pt")
            finally:
                ema.swap(model)
        if main_rank:
            save_atomic({"model": cpu_state(model.trainable_state()), "ema": cpu_state(ema.shadow), "ema_updates": ema.updates, "opt": opt.state_dict(),
                         "epoch": epoch, "step": step, "best": best, "settings": s, "drift": drift}, run_dir / "weights" / "last.pt")
            set_status(run_dir, f"RUNNING epoch {epoch + 1}/{s['epochs']}, best selection {best['selection']:.4f} at epoch {best['epoch'] + 1}")
            if not s["fixed_epochs"] and best["epoch"] >= 0 and epoch - best["epoch"] >= s["patience"]:
                stop_reason = f"early stopping: no better validation for {s['patience']} epochs (best after epoch {best['epoch'] + 1})"
        if sync.flag(1 if stop_reason else 0):
            break
    if main_rank:
        log(stop_reason or f"all {s['epochs']} epochs done")
        log(f"best: selection {best['selection']:.4f} after epoch {best['epoch'] + 1}; weights/best.pt holds the averaged weights of that epoch")
    return best


def watch_children(children, run_dir, log):
    """rank 0: if another GPU's process dies, the collective operations would wait for ever: stop the run instead."""
    def loop():
        while True:
            time.sleep(2)
            for r, p in children:
                code = p.poll()
                if code not in (None, 0):
                    log(f"FAILED: the process of rank {r} ended with code {code} (see logs/rank{r}.log); the run stops and can be resumed")
                    set_status(run_dir, "FAILED")
                    for _, q in children:
                        if q.poll() is None:
                            q.kill()
                    os._exit(1)
    threading.Thread(target=loop, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", choices=list(CFG["encoders"]), default="hibou_l")
    ap.add_argument("--tile", type=int, default=448, help="encoder tile in px; 0 = the whole photo in one encoder pass")
    ap.add_argument("--um-enc", type=float, default=0.5, choices=(0.5, 1.0), help="pixel size the encoder sees")
    ap.add_argument("--um-coarse", type=float, choices=(1.0,), help="two encoder scales: also encode the photo at this pixel size")
    ap.add_argument("--adapter", default="light", choices=("light", "vit"), help="light: tokens of one depth per pyramid level on a small convolution stem "
                    "(default); vit: the ViT-Adapter-style adapter, reading form (vit_adapter.py)")
    ap.add_argument("--um-dec", type=float, default=1.0, choices=(1.0, 0.5), help="pixel size of the decoder grid, on which the adapter and the head work "
                    "(default 1.0; 0.5 = the photo's own grid: four times the cells, Mask2Former head only)")
    ap.add_argument("--layers", type=int, nargs="*", help="encoder blocks whose tokens are used (default: depth / 4, / 2, 3 / 4, 1)")
    ap.add_argument("--head", choices=("maskrcnn", "mask2former"), default="maskrcnn")
    ap.add_argument("--m2f-init", default="mask2former_swin_l", choices=[k for k in CFG["head_weights"]])
    ap.add_argument("--control", choices=("r50", "swin_t", "swin_l"), help="no foundation model: the head's usual COCO backbone")
    ap.add_argument("--no-tokens", action="store_true", help="ablation: the adapter uses the RGB stem only")
    ap.add_argument("--no-stem", action="store_true", help="ablation: the adapter uses the encoder tokens only")
    ap.add_argument("--overlap-eval", type=float, default=0.5, choices=(0.0, 0.5), help="encoder-tile overlap at inference")
    ap.add_argument("--mask-size", type=int, default=28, choices=(28, 56), help="Mask R-CNN head: side of the predicted mask per object")
    ap.add_argument("--debias", action="store_true", help="subtract the in-tile position template from the tokens")
    ap.add_argument("--variant", default="raw", choices=VARIANTS, help="image set of the photos (scoring always uses the raw set's ground truth)")
    ap.add_argument("--lora-rank", type=int, default=0, help="fine-tune the encoder with LoRA of this rank in the query and value projections of every block (0: frozen encoder)")
    ap.add_argument("--lora-alpha", type=float, help="LoRA scale = alpha / rank (default: alpha = rank)")
    ap.add_argument("--lora-dropout", type=float, default=0.1, help="dropout on the input of the LoRA updates, in training")
    ap.add_argument("--enc-lr", type=float, help="learning rate of the encoder's trained weights (LoRA, or unfrozen blocks: the rate of the last block); "
                    "default --lr x --backbone-mult")
    ap.add_argument("--unfreeze-from", type=int, default=0, help="normal fine-tuning: train the weights of encoder blocks K .. depth (1 = every block; "
                    "0 = frozen encoder). Embeddings and the final norm stay frozen. Not together with --lora-rank")
    ap.add_argument("--layer-decay", type=float, default=1.0, help="with trained encoder weights: block k trains at --enc-lr x D ** (depth - k), "
                    "i.e. every block D times slower than the one above it (1.0 = one rate for all)")
    ap.add_argument("--enc-chunk", type=int, default=16, help="LoRA: encoder tiles per checkpointed segment (memory against speed; the gradients do not depend on it)")
    ap.add_argument("--init-from", help="weights file of a finished run (e.g. .../weights/best.pt): the adapter and the head start from it")
    ap.add_argument("--avg-first-epoch", type=int, default=20, help="saved epoch files from this epoch on enter the checkpoint mean and the averaged file")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--fixed-epochs", action="store_true", help="no early stopping (tiling study)")
    ap.add_argument("--train-all", action="store_true", help="train on the training AND the validation photos (2,009; H&E twice): nothing is held out, so early stopping, best.pt "
                    "and the scores of the validation photos mean nothing (a final model; needs --fixed-epochs; the run is not scored at the end)")
    ap.add_argument("--val-every", type=int, default=5)
    ap.add_argument("--save-every", type=int, default=10)
    ap.add_argument("--accum", type=int, default=4, help="photos per optimizer step (shared by the GPUs of --devices)")
    ap.add_argument("--group-chunk", type=int, default=64, help="photos of a step are of similar size within chunks of this many photos")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--backbone-mult", type=float, default=0.1)
    ap.add_argument("--warmup-epochs", type=float, default=2.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--clip", type=float, help="gradient-norm clip (default: 0.01 for Mask2Former, as its recipe; none for Mask R-CNN)")
    ap.add_argument("--zoom", type=float, nargs=2, default=(0.8, 1.2))
    ap.add_argument("--jitter", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-limit", type=int)
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--overfit", type=int, help="wiring test on N training photos")
    ap.add_argument("--workers", type=int, default=12, help="data-loader workers per GPU")
    ap.add_argument("--device", default="0", help="one GPU id, or cpu")
    ap.add_argument("--devices", help="several GPU ids for ONE run, e.g. 0,1,2,3 (then --device is ignored)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--resume", help="run folder to continue (its settings are used; only --device / --devices are read)")
    ap.add_argument("--no-eval", action="store_true", help="do not score the weights with evaluate.py when training ends")
    ap.add_argument("--_rank", type=int, default=0, help=argparse.SUPPRESS)       # internal: the other GPUs' processes
    ap.add_argument("--_port", type=int, help=argparse.SUPPRESS)
    ap.add_argument("--_run-dir", help=argparse.SUPPRESS)
    a = ap.parse_args()
    hf_env(CFG)
    gpus = (a.devices or a.device).split(",")
    world, rank = len(gpus), a._rank
    if world > 1:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus[rank]                 # before CUDA starts: this process sees its GPU as cuda:0
        device = "cuda:0"
    else:
        device = "cpu" if a.device == "cpu" else f"cuda:{gpus[0]}"
    runs = Path(CFG["paths"]["runs"])

    if rank > 0:                                                        # ---- one of the other GPUs' processes
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)               # end with rank 0 (PR_SET_PDEATHSIG)
        run_dir = Path(a._run_dir)
        s = stored_settings(run_dir)
        log = Log()
        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{a._port}", rank=rank, world_size=world, timeout=datetime.timedelta(minutes=30))
        try:
            train(s, run_dir, log, device, bool(a.resume), rank, world)
            log(f"rank {rank} done")
        except BaseException:
            log(f"rank {rank} FAILED\n" + traceback.format_exc())
            raise
        return

    if a.resume:
        run_dir = run_folder(CFG, a.resume, "--resume")
        if not (run_dir / "weights" / "last.pt").is_file():
            raise SystemExit(f"{run_dir}: no weights/last.pt to resume from")
        s = stored_settings(run_dir)
    else:
        s = {k: getattr(a, k) for k in MODEL_KEYS + TRAIN_KEYS}
        if s["train_all"] and not (s["fixed_epochs"] and a.no_eval):
            raise SystemExit("--train-all (every photo is a training photo) needs --fixed-epochs and --no-eval: there is nothing to stop on or to score on")
        s["zoom"] = [float(z) for z in s["zoom"]]
        if s["adapter"] != "light" and (s["control"] or s["no_tokens"] or s["no_stem"]):
            raise SystemExit("--adapter vit needs a foundation-model encoder with its tokens and the adapter's own convolution branch")
        if s["um_dec"] != 1.0 and (s["control"] or s["head"] != "mask2former" or s["um_enc"] != 0.5):
            raise SystemExit("--um-dec 0.5 needs --head mask2former and a foundation-model encoder at 0.5 µm/px")
        if s["control"]:
            if s["lora_rank"]:
                raise SystemExit("--lora-rank needs a foundation-model encoder; a control has none")
            s.update(encoder=None, tile=None, layers=None, um_coarse=None, head="maskrcnn" if s["control"] == "r50" else "mask2former", debias=False)
            s["m2f_init"] = None if s["control"] == "r50" else f"mask2former_{s['control']}"
        elif s["head"] == "maskrcnn":
            s["m2f_init"] = None
        if s["clip"] is None:
            s["clip"] = 0.01 if s["head"] == "mask2former" else 0.0
        if s["lora_rank"]:
            s["lora_alpha"] = float(s["lora_alpha"] or s["lora_rank"])
        else:                                                           # no LoRA: its settings mean nothing
            if s["enc_lr"] is not None and not s["unfreeze_from"]:
                raise SystemExit("--enc-lr is the learning rate of the encoder's trained weights; without --lora-rank or --unfreeze-from the encoder has none")
            s.update(lora_rank=0, lora_alpha=None, lora_dropout=None)
        s["unfreeze_from"] = int(s["unfreeze_from"] or 0)
        if s["unfreeze_from"] and (s["lora_rank"] or s["control"] or s["no_tokens"]):
            raise SystemExit("--unfreeze-from trains encoder blocks: not together with --lora-rank, a control or --no-tokens")
        if s["layer_decay"] != 1.0 and not (s["unfreeze_from"] or s["lora_rank"]):
            raise SystemExit("--layer-decay acts on the encoder's trained weights; this run's encoder has none")
        if not 0.0 < s["layer_decay"] <= 1.0:
            raise SystemExit("--layer-decay must be in (0, 1]")
        init = None
        if s["init_from"]:
            f = Path(s["init_from"]).resolve()
            if not f.is_file():
                raise SystemExit(f"--init-from {f}: no such file")
            s["init_from"] = str(f)
            init = {"file": str(f), "sha256": sha256(f)}
        name = model_name(s) + ("_overfit%d" % s["overfit"] if s["overfit"] else "") + (f"_{a.tag}" if a.tag else "") + f"_{stamp()}"
        run_dir = runs / run_group(s) / name
        run_dir.mkdir(parents=True)
    log = Log(run_dir / "run.log")
    set_status(run_dir, "RUNNING")
    (run_dir / "process").write_text(f"{socket.gethostname()} {os.getpid()} {now()} gpus {','.join(gpus)}\n")
    children = []
    try:
        if not a.resume:
            gt = gt_file(CFG, "val")
            (run_dir / "run_config.yaml").write_text(yaml.safe_dump({
                "stage": "train", "model": model_name(s), "launch_gpus": world, "settings": s,
                "encoder_entry": CFG["encoders"].get(s["encoder"]) if s["encoder"] else None,
                "init_from": init,
                "data": {"variant": s["variant"], "root": str(image_root(CFG, s["variant"])), "val_json": str(gt), "val_json_sha256": sha256(gt),
                         "train_json_sha256": sha256(gt.parent / "train.json"), "train_all": bool(s.get("train_all")), "validation_photos_in_training": bool(s.get("train_all"))},
                "command": " ".join(sys.argv), "code_sha256": code_sha256(), "started": now()}, sort_keys=False))
            write_versions(run_dir / "versions.txt")
        else:
            log(f"=== resume: {' '.join(sys.argv)}")
            write_versions(run_dir / f"versions_resume_{stamp()}.txt")
        if world > 1:
            sock = socket.socket()
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            sock.close()
            (run_dir / "logs").mkdir(exist_ok=True)
            for r in range(1, world):
                cmd = [sys.executable, os.path.abspath(__file__), "--_rank", str(r), "--_port", str(port), "--_run-dir", str(run_dir), "--devices", ",".join(gpus)]
                cmd += ["--resume", str(run_dir)] if a.resume else []
                fh = open(run_dir / "logs" / f"rank{r}.log", "a")
                children.append((r, subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpus[r]})))
            watch_children(children, run_dir, log)
            dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}", rank=0, world_size=world, timeout=datetime.timedelta(minutes=30))
            log(f"one run on {world} GPUs ({', '.join(gpus)}): every GPU has its own process; gradients are averaged at every step")
        train(s, run_dir, log, device, bool(a.resume), 0, world)
        for r, p in children:
            p.wait(timeout=600)
        set_status(run_dir, "DONE")
        log("STATUS DONE")
        if not a.no_eval:                                   # the averaged file, then full scoring of best, last, every saved epoch
            torch.cuda.empty_cache()                            # file and the averaged file (own log: eval/evaluate.log)
            env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
            r = subprocess.run([sys.executable, str(Path(__file__).with_name("average_checkpoints.py")), "--run", str(run_dir)], env=env)
            log(f"averaged-weights file: exit code {r.returncode}")
            r = subprocess.run([sys.executable, str(Path(__file__).with_name("evaluate.py")), "--run", str(run_dir), "--checkpoints",
                                *(["--devices", ",".join(gpus)] if world > 1 else ["--device", gpus[0]]),
                                *(["--val-limit", str(s["val_limit"])] if s.get("val_limit") else [])], env=env)   # a test run: the photos it validated on
            log(f"scoring finished with exit code {r.returncode}: {run_dir / 'eval' / 'summary.md'}")
    except BaseException:
        log("FAILED\n" + traceback.format_exc())
        set_status(run_dir, "FAILED")
        for _, p in children:
            if p.poll() is None:
                p.kill()
        raise


if __name__ == "__main__":
    main()
