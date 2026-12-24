#!/usr/bin/env python
"""Probe of encoder scales: which pixel sizes (µm/px), alone or together, give the best frozen tokens for crypts and glands?

  Stages, one process per GPU: cells, fit, score; then report on the CPU (--stage, see --help).

Same method as probe_two_scales.py (frozen tokens of the last block, one linear layer: background / crypt / gland / edge, class-balanced
cross-entropy, up to 128 cells per class and photo, 448 px tiles, raw RGB, whole photo), with
  scales   0.25, 0.5, 0.75, 1.0, 1.5 and 2.0 µm/px; every token map is placed by position on the token grid of the 0.5 µm/px copy (model.resample_tokens);
           0.25 comes from the ORIGINAL file (area to shrink, Lanczos to enlarge: photos with a coarser original hold no more detail there),
           the others are exact area means of the 0.5 µm/px copy (0.75: 3 px -> 2 px; 1.0, 1.5, 2.0: 2 x 2, 3 x 3, 4 x 4);
  variants every single scale, every pair, every triple, and all six together (token vectors of a cell side by side);
  fits     tiles without overlap at a random grid offset (as in training);  scoring: 50 % overlap (as in prediction), every cell of the whole photo;
  modes    A  grouped 4-fold cross-validation on all 2,009 photos: every photo is scored by a layer that never saw its group (patient, donor,
              slide or tissue piece; `extra.group`);
           B  the same folds on the 1,764 training photos only (the 245 validation photos neither fit nor score): the mode that decides;
           C  fitted on the 1,764 training photos, scored on the 245 validation photos (the earlier probes; must reproduce their numbers);
  blurred  the H&E photos once more, reduced to 1.195 µm/px and enlarged back (bicubic), as the large-intestine Visium patches are: scored with
           the SAME layers (which saw sharp photos only).
Rule fixed before the run: a set of scales replaces 0.5 + 1.0 only if its H&E crypt IoU (mean of ileum and colon) in mode B is at least
0.01 higher with a 95 % interval (paired bootstrap over the photos) above zero, and it is not worse on the blurred photos. A probe ranks settings
cheaply, it is not instance AP: a winner still needs a short training test.
Run folder runs/fm/v3/probe/<encoder>/probe3_scales_<encoder>_t448_<stamp>/ : STATUS, run.log, run_config.yaml, folds.json, confusion.npz (per photo and variant),
metrics.json, summary.md. The sampled cells and fitted layers live in --tmp (scratch) only.
"""
import argparse
import importlib
import itertools
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]                # src/models/fm: common, data, engine, ...
from common import Log, code_sha256, hf_env, load_config, md_table, now, set_status, write_json, write_versions
from data import LABELS, WholeImages, passthrough
from model import resample_tokens

P = importlib.import_module("probe_tokens")
CFG = load_config()
ROOT = Path(CFG["paths"]["root"])
DOMAINS = ("he_ileum", "he_colon", "ihc")
K = len(LABELS)
SCALES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
FOLDS = 4
BLUR_UM = 1.195                                              # pixel size of the large-intestine A1 patches (src/preprocessing/visium/measure_visium_scale.py)
VARIANTS = [c for n in (1, 2, 3) for c in itertools.combinations(SCALES, n)] + [SCALES]
NAME = lambda v: "+".join(f"{s:g}" for s in v)               # noqa: E731
REF = NAME((0.5, 1.0))
MODES = ("A", "B", "C")


# ---------------------------------------------------------------- photos
class Photos(torch.utils.data.Dataset):
    """All photos (training first, then validation, each in uid order) -> dict(i, uid, domain, set, group, split, labels, image (0.5 µm/px),
    image025, and for the blurred H&E photos blur05, blur025); images are uint8 tensors 3 x H x W."""

    def __init__(self, patch, blurred=False, idx=None, limit=None):
        self.parts = [WholeImages(CFG, sp, patch=patch) for sp in ("train", "val")]
        self.meta = [dict(split=sp, part=k, j=j, **{q: im["extra"][q] for q in ("uid", "domain", "set", "group", "stain", "original_file", "native_um")}, w=im["width"], h=im["height"],
                          crypts=sum(c == 1 for c, _ in polys)) for k, (sp, ds) in enumerate(zip(("train", "val"), self.parts)) for j, (im, polys) in enumerate(ds.items)]
        self.blurred = blurred
        self.idx = list(range(len(self.meta))) if idx is None else list(idx)
        if limit:
            self.idx = self.idx[:: max(1, len(self.idx) // limit)][:limit]

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, n):
        cv2.setNumThreads(1)
        i = self.idx[n]
        m = self.meta[i]
        it = self.parts[m["part"]][m["j"]]
        h, w = it["image"].shape[-2:]
        from genest.io import load_rgb
        src = load_rgb(ROOT / "dataset/dataset_raw" / m["set"] / "Images" / m["original_file"])
        big = cv2.resize(src, (2 * w, 2 * h), interpolation=cv2.INTER_AREA if 2 * w < src.shape[1] else cv2.INTER_LANCZOS4)
        out = dict(i=i, uid=m["uid"], domain=m["domain"], labels=it["labels"], image=it["image"], image025=torch.from_numpy(big).permute(2, 0, 1).contiguous())
        if self.blurred and m["domain"] != "ihc":
            a = it["image"].permute(1, 2, 0).numpy()
            f = BLUR_UM / 0.5
            low = cv2.resize(a, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
            out["blur05"] = torch.from_numpy(cv2.resize(low, (w, h), interpolation=cv2.INTER_CUBIC)).permute(2, 0, 1).contiguous()
            out["blur025"] = torch.from_numpy(cv2.resize(low, (2 * w, 2 * h), interpolation=cv2.INTER_CUBIC)).permute(2, 0, 1).contiguous()
        return out


def feed(ds, workers):
    return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=passthrough, prefetch_factor=2 if workers else None)


def folds_of(meta):
    """Group -> fold (0 .. FOLDS - 1). Groups are dealt out by size, each to the fold with the smallest load of its domain; a group that spans
    domains or sets (Dataverse patients, Sahoo tissue pieces) stays whole."""
    g = {}
    for m in meta:
        e = g.setdefault(m["group"], {})
        e[m["domain"]] = e.get(m["domain"], 0) + m["crypts"] + 1
    load = {d: np.zeros(FOLDS) for d in DOMAINS}
    out = {}
    tot = {d: sum(e.get(d, 0) for e in g.values()) for d in DOMAINS}
    for name, e in sorted(g.items(), key=lambda t: (-max(t[1].get(d, 0) / max(1, tot[d]) for d in DOMAINS), t[0])):
        cost = [sum((load[d][f] + e[d]) / tot[d] for d in e) + 1e-9 * f for f in range(FOLDS)]
        f = int(np.argmin(cost))
        out[name] = f
        for d, v in e.items():
            load[d][f] += v
    return out


# ---------------------------------------------------------------- tokens
def area32(x):
    """3 x H x W (H, W multiples of 3) -> the exact area mean on pixels 1.5 times as large."""
    w = torch.tensor([[2 / 3, 1 / 3, 0], [0, 1 / 3, 2 / 3]], device=x.device, dtype=x.dtype)
    c, h, wd = x.shape
    x = torch.einsum("chwk,jk->chwj", x.reshape(c, h, wd // 3, 3), w).reshape(c, h, wd // 3 * 2)
    return torch.einsum("chkw,jk->chjw", x.reshape(c, h // 3, 3, wd // 3 * 2), w).reshape(c, h // 3 * 2, wd // 3 * 2)


def at_scale(img05, img025, um):
    """Images in [0, 1], 3 x H x W -> the photo at `um` µm/px. Pixel k covers [k, k + 1) * um of the photo, from its top left corner."""
    if um == 0.5:
        return img05
    if um == 0.25:
        return img025
    k = {0.75: 3, 1.0: 2, 1.5: 3, 2.0: 4}[um]
    h, w = img05.shape[-2:]
    x = F.pad(img05[None], (0, (-w) % k, 0, (-h) % k), mode="replicate")[0]
    return area32(x) if um == 0.75 else F.avg_pool2d(x[None], k)[0]


@torch.no_grad()
def maps_of(st, p, img05, img025, size, overlap, gen=None):
    """-> S x C x hp x wp (float32): the tokens of every scale on the 0.5 µm/px token grid."""
    out = []
    for um in SCALES:
        tok = st.tokens(at_scale(img05, img025, um), overlap=overlap, phase="random" if gen is not None else None, generator=gen)[0]
        out.append(resample_tokens(tok[None], p * um / 0.5, p, size)[0] if um != 0.5 else tok.float())
    return torch.stack(out)


def to_gpu(t, dev):
    return t.to(dev, non_blocking=True).float().div(255)


def setup(a):
    from encoders import Encoder
    from stitch import Stitcher
    dev = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    enc = Encoder(CFG, a.encoder).to(dev)
    return dev, enc, Stitcher(enc, tile=448, tile_batch=64)


def shard_idx(ds, a):
    """Photos of this shard: all photos dealt out by size, so that the shards take equally long."""
    order = sorted(ds.idx, key=lambda i: -ds.meta[i]["w"] * ds.meta[i]["h"])
    return order[a.shard :: a.shards]


# ---------------------------------------------------------------- stages
def cells(a, run, tmp, log):
    dev, enc, st = setup(a)
    ds = Photos(enc.patch, limit=a.limit)
    ds.idx = shard_idx(ds, a)
    feats, labs, pid, t0 = [], [], [], time.time()
    for n, it in enumerate(feed(ds, a.workers), 1):
        lab = it["labels"].to(dev)
        gen = torch.Generator().manual_seed(1_000_003 * a.seed + it["i"])
        maps = maps_of(st, enc.patch, to_gpu(it["image"], dev), to_gpu(it["image025"], dev), tuple(lab.shape), 0.0, gen)
        idx = []
        for k in range(K):
            c = (lab.reshape(-1) == k).nonzero()[:, 0]
            if len(c):
                idx.append(c[torch.randperm(len(c), generator=gen)[: a.cells].to(dev)])
        idx = torch.cat(idx)
        feats.append(maps.flatten(2)[:, :, idx].permute(2, 0, 1).half().cpu().numpy())           # n x S x C
        labs.append(lab.reshape(-1)[idx].cpu().numpy().astype(np.int8))
        pid.append(np.full(len(idx), it["i"], np.int32))
        if n % 50 == 0 or n == len(ds):
            log(f"cells shard {a.shard}: photo {n}/{len(ds)}, {(time.time() - t0) / n:.2f} s per photo, peak GPU {torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == 'cuda' else 0:.1f} GB")
    np.save(tmp / f"cells_{a.shard}.npy", np.concatenate(feats))
    np.savez(tmp / f"cells_{a.shard}_meta.npz", y=np.concatenate(labs), photo=np.concatenate(pid))
    log(f"cells shard {a.shard}: {sum(map(len, labs)):,} cells of {len(ds)} photos in {(time.time() - t0) / 60:.1f} min")


def fit_gpu(x, y, idx, cols, epochs, dev, seed):
    """probe_tokens.fit_linear on the GPU. x: N x S x C float16 (GPU), idx: rows, cols: scale numbers. -> (mean, std, weight, bias), float32 on the CPU."""
    c = x.shape[2]
    n = len(idx)
    s1, s2 = torch.zeros(len(cols) * c, device=dev, dtype=torch.float64), torch.zeros(len(cols) * c, device=dev, dtype=torch.float64)
    for i in range(0, n, 65536):
        b = x[idx[i : i + 65536]][:, cols].flatten(1).double()
        s1 += b.sum(0)
        s2 += (b * b).sum(0)
    mean = (s1 / n).float()
    std = ((s2 - s1 * s1 / n) / max(1, n - 1)).clamp_min(0).sqrt().float().clamp_min(1e-6)
    cnt = torch.bincount(y[idx], minlength=K).float()
    weight = cnt.sum() / (K * cnt.clamp_min(1))
    lin = torch.nn.Linear(len(cols) * c, K).to(dev)
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=1e-4)
    bs = 8192
    steps = epochs * max(1, n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    g = torch.Generator(device=dev).manual_seed(seed)
    for _ in range(epochs):
        perm = idx[torch.randperm(n, generator=g, device=dev)]
        for i in range(0, n - bs + 1 if n >= bs else n, bs):
            j = perm[i : i + bs]
            xb = (x[j][:, cols].flatten(1).float() - mean) / std
            loss = F.cross_entropy(lin(xb), y[j], weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched.last_epoch < steps:
                sched.step()
    return mean.cpu(), std.cpu(), lin.weight.detach().cpu(), lin.bias.detach().cpu()


def fit(a, run, tmp, log):
    dev = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    files = sorted(tmp.glob("cells_*_meta.npz"))
    y = torch.from_numpy(np.concatenate([np.load(f)["y"] for f in files]).astype(np.int64)).to(dev)
    photo = np.concatenate([np.load(f)["photo"] for f in files])
    x = torch.cat([torch.from_numpy(np.load(str(f).replace("_meta.npz", ".npy"))).to(dev) for f in files])
    ds = Photos(CFG["encoders"][a.encoder]["patch"])
    fold = json.loads((run / "folds.json").read_text())["fold_of_photo"]
    fo = np.array([fold[i] for i in photo])
    tr = np.array([ds.meta[i]["split"] == "train" for i in photo])
    jobs = [(v, mode, f) for v in range(len(VARIANTS)) for mode in MODES for f in (range(FOLDS) if mode != "C" else (-1,))]
    jobs = sorted(jobs, key=lambda j: -len(VARIANTS[j[0]]))[a.shard :: a.shards]
    out, t0 = {}, time.time()
    for n, (v, mode, f) in enumerate(jobs, 1):
        sel = {"A": fo != f, "B": tr & (fo != f), "C": tr}[mode]
        idx = torch.from_numpy(np.flatnonzero(sel)).to(dev)
        out[(v, mode, f)] = fit_gpu(x, y, idx, [SCALES.index(s) for s in VARIANTS[v]], a.epochs, dev, a.seed)
        if n % 20 == 0 or n == len(jobs):
            log(f"fit shard {a.shard}: {n}/{len(jobs)} layers, {(time.time() - t0) / n:.1f} s per layer ({len(y):,} cells)")
    torch.save(out, tmp / f"layers_{a.shard}.pt")


def score(a, run, tmp, log):
    dev, enc, st = setup(a)
    L = {}
    for f in sorted(tmp.glob("layers_*.pt")):
        L.update({k: tuple(t.to(dev) for t in v) for k, v in torch.load(f, weights_only=False).items()})
    ds = Photos(enc.patch, blurred=True, limit=a.limit)
    ds.idx = shard_idx(ds, a)
    fold = json.loads((run / "folds.json").read_text())["fold_of_photo"]
    cols = [[SCALES.index(s) for s in v] for v in VARIANTS]
    res, t0 = {}, time.time()

    def confusions(maps, lab, i):
        m = ds.meta[i]
        flat, y = maps.flatten(2), lab.reshape(-1)                      # S x C x n
        cm = np.zeros((len(VARIANTS), len(MODES), K, K), np.int64)
        keys = {"A": fold[i], "B": fold[i] if m["split"] == "train" else None, "C": -1 if m["split"] == "val" else None}
        for v, cs in enumerate(cols):
            xx = flat[cs].flatten(0, 1).t()                             # n x (k C)
            for q, mode in enumerate(MODES):
                if keys[mode] is None:
                    continue
                mean, std, w, b = L[(v, mode, keys[mode])]
                pred = (((xx - mean) / std) @ w.t() + b).argmax(1)
                cm[v, q] = P.confusion(pred, y).numpy().astype(np.int64)
        return cm

    with torch.no_grad():
        for n, it in enumerate(feed(ds, a.workers), 1):
            lab = it["labels"].to(dev)
            maps = maps_of(st, enc.patch, to_gpu(it["image"], dev), to_gpu(it["image025"], dev), tuple(lab.shape), 0.5)
            res[it["i"]] = [confusions(maps, lab, it["i"]), None]
            del maps
            if "blur05" in it:
                maps = maps_of(st, enc.patch, to_gpu(it["blur05"], dev), to_gpu(it["blur025"], dev), tuple(lab.shape), 0.5)
                res[it["i"]][1] = confusions(maps, lab, it["i"])
                del maps
            if n % 25 == 0 or n == len(ds):
                log(f"score shard {a.shard}: photo {n}/{len(ds)}, {(time.time() - t0) / n:.2f} s per photo, peak GPU {torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == 'cuda' else 0:.1f} GB")
    ids = sorted(res)
    np.savez_compressed(tmp / f"cm_{a.shard}.npz", ids=np.array(ids), cm=np.stack([res[i][0] for i in ids]),
                        bids=np.array([i for i in ids if res[i][1] is not None]), bcm=np.stack([res[i][1] for i in ids if res[i][1] is not None]) if any(res[i][1] is not None for i in ids) else np.zeros((0, len(VARIANTS), len(MODES), K, K), np.int64))
    log(f"score shard {a.shard}: done in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- report
def iou_of(cm):
    """... x K x K -> ... x K IoU per class."""
    tp = np.diagonal(cm, axis1=-2, axis2=-1).astype(float)
    den = cm.sum(-1) + cm.sum(-2) - tp
    return np.where(den > 0, tp / np.maximum(den, 1e-9), np.nan)


def summarize(cm, dom):
    """cm: n x K x K of one variant and mode, dom: domain of each photo -> dict of numbers."""
    r = {}
    for d in DOMAINS:
        s = cm[dom == d].sum(0)
        v = iou_of(s) if s.sum() else np.full(K, np.nan)
        r[d] = {LABELS[k]: float(v[k]) for k in range(K)}
        r[d]["mIoU"] = float(np.nanmean(v)) if s.sum() else float("nan")
    r["he"] = {q: float(np.mean([r["he_ileum"][q], r["he_colon"][q]])) for q in r["ihc"]}
    return r


def boot(cm, ref, dom, group, draws=2000, seed=0):
    """Paired bootstrap of the difference (variant minus reference) of the H&E crypt IoU and mIoU (mean of ileum and colon) and the IHC mIoU:
    photos resampled within their domain, and whole groups resampled. -> {metric: (diff, lo, hi, group lo, group hi)}."""
    rng = np.random.default_rng(seed)
    out = {}
    stat = {"he_crypt": (("he_ileum", "he_colon"), 1), "he_miou": (("he_ileum", "he_colon"), None), "ihc_miou": (("ihc",), None)}
    for name, (ds, cls) in stat.items():
        d0, B, G = 0.0, np.zeros(draws), np.zeros(draws)
        for d in ds:
            ix = np.flatnonzero(dom == d)
            if not len(ix):
                return None
            a, b = cm[ix].reshape(len(ix), -1).astype(float), ref[ix].reshape(len(ix), -1).astype(float)

            def val(w):                                                # draws x photos weights -> draws
                q = []
                for m in (a, b):
                    v = iou_of((w @ m).reshape(-1, K, K))
                    q.append(v[:, cls] if cls is not None else np.nanmean(v, 1))
                return q[0] - q[1]
            d0 += float(val(np.ones((1, len(ix))))[0]) / len(ds)
            B += val(rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=draws).astype(float)) / len(ds)
            gs, inv = np.unique(group[ix], return_inverse=True)
            G += val(rng.multinomial(len(gs), np.full(len(gs), 1 / len(gs)), size=draws).astype(float)[:, inv]) / len(ds)
        out[name] = [round(float(x), 4) for x in (d0, *np.percentile(B, (2.5, 97.5)), *np.percentile(G, (2.5, 97.5)))]
    return out


def report(a, run, tmp, log):
    ds = Photos(CFG["encoders"][a.encoder]["patch"])
    z = [np.load(f) for f in sorted(tmp.glob("cm_*.npz"))]
    ids = np.concatenate([q["ids"] for q in z])
    order = np.argsort(ids)
    ids, cm = ids[order], np.concatenate([q["cm"] for q in z])[order]
    bids = np.concatenate([q["bids"] for q in z])
    bo = np.argsort(bids)
    bids, bcm = bids[bo], np.concatenate([q["bcm"] for q in z])[bo]
    if len(ids) != len(ds) and not a.limit:
        raise SystemExit(f"only {len(ids)} of {len(ds)} photos were scored")
    np.savez_compressed(run / "confusion.npz", ids=ids, cm=cm, blurred_ids=bids, blurred_cm=bcm, variants=np.array([NAME(v) for v in VARIANTS]), uid=np.array([ds.meta[i]["uid"] for i in ids]))
    meta = [ds.meta[i] for i in ids]
    dom, grp = np.array([m["domain"] for m in meta]), np.array([m["group"] for m in meta])
    bmeta = [ds.meta[i] for i in bids]
    bdom, bgrp = np.array([m["domain"] for m in bmeta]), np.array([m["group"] for m in bmeta])
    r0 = [NAME(v) for v in VARIANTS].index(REF)
    M = {"encoder": a.encoder, "finished": now(), "photos": len(ids), "reference": REF, "variants": {}}
    for v, vt in enumerate(VARIANTS):
        e = {"scales": list(vt)}
        for q, mode in enumerate(MODES):
            keep = cm[:, v, q].sum((1, 2)) > 0
            e[mode] = summarize(cm[keep, v, q], dom[keep])
            e[mode]["photos"] = int(keep.sum())
            if mode in ("A", "B", "C") and len(set(dom[keep])) == 3:
                e[mode]["minus_ref"] = boot(cm[keep, v, q], cm[keep, r0, q], dom[keep], grp[keep])
            bk = bcm[:, v, q].sum((1, 2)) > 0
            s = summarize(bcm[bk, v, q], bdom[bk])
            e[mode + "_blurred"] = {"he": s["he"], "he_ileum": s["he_ileum"], "he_colon": s["he_colon"], "photos": int(bk.sum())}
            if len(set(bdom[bk])) == 2:
                bb = {}
                # (the bootstrap of boot() needs the IHC domain: the same arithmetic on the H&E photos)
                rng = np.random.default_rng(0)
                for nm, cls in (("he_crypt", 1), ("he_miou", None)):
                    B, d0 = np.zeros(2000), 0.0
                    for d in ("he_ileum", "he_colon"):
                        ix = np.flatnonzero(bk)[bdom[bk] == d]
                        x, y = bcm[ix, v, q].reshape(len(ix), -1).astype(float), bcm[ix, r0, q].reshape(len(ix), -1).astype(float)
                        f = lambda w, m: (lambda u: u[:, cls] if cls is not None else np.nanmean(u, 1))(iou_of((w @ m).reshape(-1, K, K)))   # noqa: E731
                        d0 += float((f(np.ones((1, len(ix))), x) - f(np.ones((1, len(ix))), y))[0]) / 2
                        w = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=2000).astype(float)
                        B += (f(w, x) - f(w, y)) / 2
                    bb[nm] = [round(float(t), 4) for t in (d0, *np.percentile(B, (2.5, 97.5)))]
                e[mode + "_blurred"]["minus_ref"] = bb
        # crypt and gland IoU by category in mode A
        cat = {}
        for st_, stain in sorted({(m["set"], m["stain"]) for m in meta}):
            ix = np.array([m["set"] == st_ and m["stain"] == stain for m in meta])
            u = iou_of(cm[ix, v, 0].sum(0))
            cat[f"{st_} {stain}"] = [round(float(u[1]), 4), round(float(u[2]), 4)]
        e["category_crypt_gland_A"] = cat
        M["variants"][NAME(vt)] = e
    V = M["variants"]
    passed = []
    for n, e in V.items():
        d, b = e["B"].get("minus_ref"), e["B_blurred"].get("minus_ref")
        e["passes_rule"] = bool(d and b and d["he_crypt"][0] >= 0.01 and d["he_crypt"][1] > 0 and b["he_crypt"][2] >= 0)
        if e["passes_rule"]:
            passed.append(n)
    M["passing"] = sorted(passed, key=lambda n: -V[n]["B"]["he"]["crypt"])
    write_json(run / "metrics.json", M)
    f3 = lambda x: "–" if x is None or x != x else f"{x:.3f}"                # noqa: E731
    sg = lambda t: "–" if not t else f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"   # noqa: E731
    rows = []
    for n, e in sorted(V.items(), key=lambda t: -t[1]["B"]["he"]["crypt"]):
        rows.append({"Scales (µm/px)": f"**{n}**" if n == REF else n, "B: H&E crypt": f3(e["B"]["he"]["crypt"]), "B: minus 0.5+1 [95 %]": sg(e["B"].get("minus_ref", {}).get("he_crypt") if e["B"].get("minus_ref") else None),
                     "B: H&E mIoU": f3(e["B"]["he"]["mIoU"]), "B: H&E gland": f3(e["B"]["he"]["gland"]), "B: IHC mIoU": f3(e["B"]["ihc"]["mIoU"]),
                     "B blurred: H&E crypt": f3(e["B_blurred"]["he"]["crypt"]), "B blurred: minus 0.5+1 [95 %]": sg(e["B_blurred"].get("minus_ref", {}).get("he_crypt")),
                     "A (2,009): H&E crypt / mIoU / IHC mIoU": f"{f3(e['A']['he']['crypt'])} / {f3(e['A']['he']['mIoU'])} / {f3(e['A']['ihc']['mIoU'])}", "C (245): H&E crypt / mIoU": f"{f3(e['C']['he']['crypt'])} / {f3(e['C']['he']['mIoU'])}",
                     "Rule": "passes" if e["passes_rule"] else ""})
    (run / "summary.md").write_text(f"# Scale probe, {a.encoder} ({now()})\n\nFrozen tokens (last block), one linear layer, 448 px tiles, raw RGB, whole photo, 50 % overlap when scored; {len(ids)} photos. A = grouped cross-validation "
                                    "on all photos, B = on the 1,764 training photos (decides), C = fitted on training, scored on validation; blurred = H&E photos reduced to 1.195 µm/px and enlarged. IoU per cell; H&E = mean of ileum and colon; "
                                    "differences: paired bootstrap over the photos. Sorted by B, H&E crypt IoU.\n\n" + md_table(rows, list(rows[0])) + f"\n\nRule (fixed before the run): {', '.join(M['passing']) or 'no set of scales passes'}.\n")
    for n in ("0.5", "1", REF):
        if n in V:
            log(f"check [{n:>6s}] C (as the earlier probes): H&E mIoU {f3(V[n]['C']['he']['mIoU'])}, H&E crypt {f3(V[n]['C']['he']['crypt'])}, gland {f3(V[n]['C']['he']['gland'])}, IHC mIoU {f3(V[n]['C']['ihc']['mIoU'])}")
    log("passing the rule: " + (", ".join(M["passing"]) or "none"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=("init", "cells", "fit", "score", "report"))
    ap.add_argument("--run", required=True, help="run folder")
    ap.add_argument("--tmp", required=True, help="scratch folder for the sampled cells and fitted layers")
    ap.add_argument("--encoder", required=True, choices=list(CFG["encoders"]))
    ap.add_argument("--device", default="0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--cells", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="test: only so many photos")
    a = ap.parse_args()
    hf_env(CFG)
    run, tmp = Path(a.run), Path(a.tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    log = Log(run / "run.log")
    try:
        if a.stage == "init":
            run.mkdir(parents=True, exist_ok=True)
            ds = Photos(CFG["encoders"][a.encoder]["patch"])
            fo = folds_of(ds.meta)
            per = [fo[m["group"]] for m in ds.meta]
            tab = {d: [sum(1 for m, f in zip(ds.meta, per) if m["domain"] == d and f == k) for k in range(FOLDS)] for d in DOMAINS}
            write_json(run / "folds.json", {"fold_of_group": fo, "fold_of_photo": per, "uid": [m["uid"] for m in ds.meta], "photos_per_domain_and_fold": tab})
            (run / "run_config.yaml").write_text(yaml.safe_dump({"stage": "probe of encoder scales", "encoder": a.encoder, "scales_um": list(SCALES), "variants": [NAME(v) for v in VARIANTS], "tile_px": 448, "layers": "last block",
                                                                 "folds": FOLDS, "cells_per_class_per_photo": a.cells, "epochs": a.epochs, "seed": a.seed, "blurred_um": BLUR_UM, "reference": REF, "photos": len(ds),
                                                                 "command": " ".join(sys.argv), "code_sha256": code_sha256()}, sort_keys=False))
            write_versions(run / "versions.txt")
            set_status(run, "RUNNING")
            log(f"scale probe: {a.encoder}, scales {SCALES}, {len(VARIANTS)} variants, {len(ds)} photos; photos per fold {tab}")
        else:
            {"cells": cells, "fit": fit, "score": score, "report": report}[a.stage](a, run, tmp, log)
            if a.stage == "report":
                set_status(run, "DONE")
                log("STATUS DONE")
    except BaseException:
        log(f"FAILED in stage {a.stage}, shard {a.shard}\n" + traceback.format_exc())
        set_status(run, "FAILED")
        raise


if __name__ == "__main__":
    main()
