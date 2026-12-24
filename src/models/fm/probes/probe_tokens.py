#!/usr/bin/env python
"""Stage A probe: how good are an encoder's frozen tokens for crypts and glands, and what does tiling do to them?

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/probes/probe_tokens.py --encoder hibou_l --tile 448 --um 0.5 --device 0 [--tag NAME]
        [--train-limit N] [--val-limit N] [--layers 24 | 6 12 18 24]
  $PY src/models/fm/probes/probe_tokens.py --summarize                 table of all probe runs -> results/fm/v3/analysis/probe_summary.md

Method (nothing is trained except one linear layer per variant):
1. every training photo (whole, at --um µm/px) is encoded in tiles of --tile px with a random grid offset, the tokens
   are stitched into one map (stitch.py), and up to 128 cells per class are sampled from it;
2. a linear layer (after standardizing the features) is fitted on those cells: background / crypt / gland / edge
   (edge = the cell contains an instance outline; data.cell_labels);
3. every validation photo is encoded and every cell classified. Reported per domain: IoU per class.
Variants scored from the same tiles:
   raw / debiased      without / with the position template subtracted (stitch.position_template);
   o0 / o50            inference tiles without overlap / with 50 % overlap.
Tiling diagnostics on the validation photos:
   seam ratio          token difference between neighbours across a tile border / inside a tile (1.0 = no seam);
   phase consistency   cosine similarity of a cell's token under two tile offsets (0 and half a tile);
   border accuracy     cell accuracy next to a tile border minus elsewhere.
With --um 1.0 the cells are 2x coarser; `mIoU on the 0.5 µm/px grid` scores the upsampled logits on the grid of the
0.5 µm/px runs, so the two scales can be compared.
Run folder runs/fm/v3/probe/<encoder>/probe_<encoder>_t<tile>_um<um>[_tag]_<stamp>/: STATUS, run.log, run_config.yaml, metrics.json.
(All probe runs live in runs/fm/v3/probe/, one folder per encoder.)
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]                # src/models/fm: common, data, engine, ...
from common import Log, code_sha256, hf_env, load_config, md_table, now, set_status, stamp, write_json, write_versions
from data import LABELS, WholeImages, loader

CFG = load_config()
PROBE_DIR = Path(CFG["paths"]["runs"]) / "probe"         # <encoder>/<run>: every probe run folder (this script's, probe_two_scales.py's and probe_scales.py's)
DOMAINS = ("he_ileum", "he_colon", "ihc")
K = len(LABELS)
TILE_BATCH = {224: 256, 448: 64, 896: 16, 1344: 6, 1792: 3}


def fit_linear(x, y, epochs, device, seed=0):
    """Standardize + linear layer, class-balanced cross-entropy. x: n x C float16 (CPU), y: n int64. -> (mean, std, W, b)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    mean = x.float().mean(0)
    std = x.float().std(0).clamp_min(1e-6)
    counts = torch.bincount(y, minlength=K).float()
    weight = (counts.sum() / (K * counts.clamp_min(1))).to(device)
    lin = torch.nn.Linear(x.shape[1], K).to(device)
    torch.manual_seed(seed)
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * max(1, x.shape[0] // 8192)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    m, s = mean.to(device), std.to(device)
    n = x.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n - 8191 if n >= 8192 else n, 8192):
            idx = perm[i:i + 8192]
            xb, yb = ((x[idx].to(device).float() - m) / s), y[idx].to(device)
            loss = F.cross_entropy(lin(xb), yb, weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched.last_epoch < steps:
                sched.step()
    return m, s, lin.eval()


def logits_of(tok, probe):
    """C x h x w tokens -> K x h x w logits."""
    m, s, lin = probe
    c, h, w = tok.shape
    x = (tok.permute(1, 2, 0).reshape(-1, c) - m) / s
    return lin(x).reshape(h, w, K).permute(2, 0, 1)


def confusion(pred, lab):
    return torch.bincount((lab.reshape(-1) * K + pred.reshape(-1)), minlength=K * K).reshape(K, K).cpu().double()


def iou(cm):
    tp = np.diag(cm)
    den = cm.sum(0) + cm.sum(1) - tp
    return [float(tp[k] / den[k]) if den[k] else float("nan") for k in range(K)]


def seam_stats(tok, t):
    """Sum and count of neighbour differences across tile borders and inside tiles (grid phase 0, no overlap)."""
    out = {}
    for axis, d in (("y", (tok[:, 1:] - tok[:, :-1]).norm(dim=0)), ("x", (tok[:, :, 1:] - tok[:, :, :-1]).norm(dim=0))):
        n = d.shape[0] if axis == "y" else d.shape[1]
        border = ((torch.arange(n, device=tok.device) + 1) % t == 0)
        db = d[border] if axis == "y" else d[:, border]
        di = d[~border] if axis == "y" else d[:, ~border]
        out[axis] = (float(db.sum()), int(db.numel()), float(di.sum()), int(di.numel()))
    return out


def border_mask(h, w, t, device):
    """Cells next to a tile border (grid phase 0, no overlap)."""
    y = torch.arange(h, device=device) % t
    x = torch.arange(w, device=device) % t
    by, bx = (y == 0) | (y == t - 1), (x == 0) | (x == t - 1)
    return by[:, None] | bx[None, :]


def run(a, run_dir, log):
    from encoders import Encoder
    from stitch import Stitcher
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    e = CFG["encoders"][a.encoder]
    p = e["patch"]
    scale = 0.5 / a.um                                       # factor on the 0.5 µm/px image
    layers = a.layers or [e["depth"]]
    direct = a.tile == 0                                     # the whole photo in one encoder pass, no tiles
    tile = (a.tile // p) * p
    t = (tile // p) if not direct else 10 ** 9               # direct: no tile border anywhere
    enc = Encoder(CFG, a.encoder, layers=layers).to(device)
    st = Stitcher(enc, tile=None if direct else tile, tile_batch=a.tile_batch or TILE_BATCH.get(a.tile, 8))
    tr = WholeImages(CFG, "train", scale=scale, limit=a.train_limit, patch=p)
    va = WholeImages(CFG, "val", scale=scale, limit=a.val_limit, patch=p)
    log(f"probe: encoder {a.encoder} ({enc.source.split('hub/')[-1]}), layers {layers}, "
        + ("direct (whole photo in one pass), " if direct else f"tile {tile} px = {t} tokens, ") +
        f"{a.um} µm/px (cells of {a.um * p:.1f} µm), train {len(tr)} / val {len(va)} photos, device {device}")
    (run_dir / "run_config.yaml").write_text(yaml.safe_dump({
        "stage": "probe", "encoder": a.encoder, "encoder_entry": e, "layers": layers, "direct": direct,
        "tile_px": None if direct else tile, "tile_tokens": None if direct else t,
        "um_per_px": a.um, "train_photos": len(tr), "val_photos": len(va), "cells_per_class_per_photo": a.cells,
        "epochs": a.epochs, "template_photos": a.template_photos, "data": str(tr.gt_path.parent), "seed": a.seed,
        "command": " ".join(sys.argv), "code_sha256": code_sha256()}, sort_keys=False))
    write_versions(run_dir / "versions.txt")
    if direct:
        return run_direct(a, run_dir, log, enc, st, tr, va, device, layers, p, scale)
    gen = torch.Generator().manual_seed(a.seed)
    cat = lambda maps: torch.cat(maps, 0) if len(maps) > 1 else maps[0]  # noqa: E731 - several layers: channels concatenated

    # 1) position template from training photos
    t0 = time.time()
    sub = WholeImages(CFG, "train", scale=scale, limit=a.template_photos)
    tmpl, n_tmpl = st.position_template((it["image"].to(device).float().div(255) for it in loader(sub, a.workers)), n_phases=2, generator=gen)
    if tmpl is None:                                         # no photo holds a complete tile: debiased = raw
        tmpl, rel = [torch.zeros(enc.dim, t, t, device=device) for _ in layers], None
        log(f"position template: no complete tile in {len(sub)} photos (photos smaller than a tile); debiased tokens = raw tokens")
    else:
        rel = float(torch.cat([x.reshape(-1) for x in tmpl]).pow(2).mean().sqrt())
        log(f"position template: {n_tmpl} complete tiles of {len(sub)} photos, {time.time() - t0:.0f} s; RMS of the position-dependent part {rel:.3f}")

    # 2) training cells
    feats = {"raw": [], "deb": []}
    labs = []
    torch.cuda.reset_peak_memory_stats(device) if device != "cpu" else None
    t0, px, enc_s = time.time(), 0, 0.0
    for n, it in enumerate(loader(tr, a.workers, shuffle=True, generator=gen), 1):
        img = it["image"].to(device).float().div(255)
        lab = it["labels"].to(device)
        if device != "cpu":
            torch.cuda.synchronize(device)
        te = time.time()
        g = st.grid(img.shape[-2], img.shape[-1], 0.0, "random", gen)
        toks = st.tile_tokens(st.tiles(img, g))
        if device != "cpu":
            torch.cuda.synchronize(device)
        enc_s += time.time() - te
        px += img.shape[-2] * img.shape[-1]
        maps = {"raw": cat([st.fold(tk, g, 0.0) for tk in toks]), "deb": cat([st.fold(tk, g, 0.0, tmpl[k]) for k, tk in enumerate(toks)])}
        idx = []
        for k in range(K):
            cand = (lab.reshape(-1) == k).nonzero()[:, 0]
            if len(cand):
                idx.append(cand[torch.randperm(len(cand), generator=gen)[:a.cells].to(device)])
        idx = torch.cat(idx)
        for v in feats:
            feats[v].append(maps[v].flatten(1)[:, idx].t().half().cpu())
        labs.append(lab.reshape(-1)[idx].cpu())
        if n % 300 == 0 or n == len(tr):
            log(f"  train photos {n}/{len(tr)}, {(time.time() - t0) / n:.2f} s per photo (encoder {enc_s / n:.2f} s), cells {sum(len(x) for x in labs):,}")
    speed = {"encoder_megapixels_per_s": px / 1e6 / enc_s, "encoder_s_per_photo": enc_s / len(tr), "wall_s_per_photo": (time.time() - t0) / len(tr),
             "gpu_peak_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device != "cpu" else None}
    y = torch.cat(labs)
    log(f"training cells: {len(y):,} ({', '.join(f'{LABELS[k]} {int((y == k).sum()):,}' for k in range(K))}); encoder "
        f"{speed['encoder_megapixels_per_s']:.1f} megapixels/s, peak GPU memory {speed['gpu_peak_gb']} GB")

    # 3) linear probes
    probes = {}
    for v in feats:
        t0 = time.time()
        probes[v] = fit_linear(torch.cat(feats[v]), y, a.epochs, device, a.seed)
        with torch.no_grad():
            m, s, lin = probes[v]
            xs = torch.cat(feats[v])[::7].to(device).float()
            acc = float((lin((xs - m) / s).argmax(1).cpu() == y[::7]).float().mean())
        log(f"linear probe [{v}]: fitted in {time.time() - t0:.0f} s, accuracy on the training cells {acc:.3f}")
    del feats

    # 4) validation
    variants = ("raw_o0", "deb_o0", "raw_o50", "deb_o50")
    cms = {v: {d: np.zeros((K, K)) for d in DOMAINS} for v in variants}
    cms05 = {v: {d: np.zeros((K, K)) for d in DOMAINS} for v in variants} if scale != 1.0 else None
    seam = {v: {"y": [0.0, 0, 0.0, 0], "x": [0.0, 0, 0.0, 0]} for v in ("raw", "deb")}
    cos = {"raw": [0.0, 0], "deb": [0.0, 0]}
    bacc = {v: [0.0, 0, 0.0, 0] for v in ("raw_o0", "deb_o0")}          # correct / count at borders, correct / count elsewhere
    with torch.no_grad():
        for n, it in enumerate(loader(va, a.workers), 1):
            img = it["image"].to(device).float().div(255)
            lab = it["labels"].to(device)
            h, w = img.shape[-2:]
            out = {}
            for ov, key in ((0.0, "o0"), (0.5, "o50")):
                g = st.grid(h, w, ov, None)
                toks = st.tile_tokens(st.tiles(img, g))
                out[f"raw_{key}"] = cat([st.fold(tk, g, ov) for tk in toks])
                out[f"deb_{key}"] = cat([st.fold(tk, g, ov, tmpl[k]) for k, tk in enumerate(toks)])
            g = st.grid(h, w, 0.0, (t // 2, t // 2))
            toks = st.tile_tokens(st.tiles(img, g))
            shifted = {"raw": cat([st.fold(tk, g, 0.0) for tk in toks]), "deb": cat([st.fold(tk, g, 0.0, tmpl[k]) for k, tk in enumerate(toks)])}
            bm = border_mask(lab.shape[0], lab.shape[1], t, device)
            for v in variants:
                lg = logits_of(out[v], probes[v[:3]])
                pred = lg.argmax(0)
                cms[v][it["domain"]] += confusion(pred, lab).numpy()
                if cms05 is not None:
                    l05 = it["labels05"].to(device)
                    up = F.interpolate(lg[None], size=tuple(l05.shape), mode="bilinear", align_corners=False)[0].argmax(0)
                    cms05[v][it["domain"]] += confusion(up, l05).numpy()
                if v in bacc and bm.any() and (~bm).any():
                    ok = pred == lab
                    bacc[v][0] += float(ok[bm].sum()); bacc[v][1] += int(bm.sum())
                    bacc[v][2] += float(ok[~bm].sum()); bacc[v][3] += int((~bm).sum())
            for v in ("raw", "deb"):
                ss = seam_stats(out[f"{v}_o0"], t)
                for ax in ("y", "x"):
                    for i in range(4):
                        seam[v][ax][i] += ss[ax][i]
                c = F.cosine_similarity(out[f"{v}_o0"], shifted[v], dim=0)
                cos[v][0] += float(c.sum()); cos[v][1] += int(c.numel())
            if n % 60 == 0 or n == len(va):
                log(f"  validation photos {n}/{len(va)}")

    def summarize(cm_by_dom):
        r = {}
        for d in DOMAINS:
            r[d] = dict(zip([LABELS[k] for k in range(K)], iou(cm_by_dom[d])))
            r[d]["mIoU"] = float(np.nanmean(list(r[d].values())))
        r["mean_of_domains"] = {k: float(np.nanmean([r[d][k] for d in DOMAINS])) for k in list(r[DOMAINS[0]])}
        r["he_mean"] = {k: float(np.nanmean([r[d][k] for d in ("he_ileum", "he_colon")])) for k in list(r[DOMAINS[0]])}
        return r

    def ratio(sv):
        b = (sv["y"][0] + sv["x"][0]) / max(1, sv["y"][1] + sv["x"][1])
        i = (sv["y"][2] + sv["x"][2]) / max(1, sv["y"][3] + sv["x"][3])
        return (b / i) if (sv["y"][1] + sv["x"][1]) and i else None

    m = {"run": str(run_dir), "encoder": a.encoder, "layers": layers, "tile_px": tile, "um_per_px": a.um, "cell_um": a.um * p,
         "train_photos": len(tr), "val_photos": len(va), "training_cells": int(len(y)), "speed": speed,
         "template_rms": rel, "iou": {v: summarize(cms[v]) for v in variants},
         "iou_on_0.5um_grid": {v: summarize(cms05[v]) for v in variants} if cms05 is not None else None,
         "seam_ratio": {v: ratio(seam[v]) for v in seam}, "phase_cosine": {v: (cos[v][0] / cos[v][1] if cos[v][1] else None) for v in cos},
         "border_accuracy_minus_inside": {v: ((bacc[v][0] / bacc[v][1]) - (bacc[v][2] / bacc[v][3])) if bacc[v][1] and bacc[v][3] else None for v in bacc},
         "finished": now()}
    write_json(run_dir / "metrics.json", m)
    f3 = lambda x: "–" if x is None or x != x else f"{x:.3f}"  # noqa: E731
    for v in variants:
        r = m["iou"][v]
        log(f"[{v}] mIoU H&E {f3(r['he_mean']['mIoU'])} (ileum {f3(r['he_ileum']['mIoU'])}, colon {f3(r['he_colon']['mIoU'])}), IHC {f3(r['ihc']['mIoU'])}; "
            f"H&E crypt {f3(r['he_mean']['crypt'])}, gland {f3(r['he_mean']['gland'])}, edge {f3(r['he_mean']['edge'])}")
    log(f"seam ratio raw {f3(m['seam_ratio']['raw'])}, debiased {f3(m['seam_ratio']['deb'])}; phase cosine raw {f3(m['phase_cosine']['raw'])}, "
        f"debiased {f3(m['phase_cosine']['deb'])}; border accuracy minus inside: raw {f3(m['border_accuracy_minus_inside']['raw_o0'])}, "
        f"debiased {f3(m['border_accuracy_minus_inside']['deb_o0'])}")
    return m


def run_direct(a, run_dir, log, enc, st, tr, va, device, layers, p, scale):
    """Direct mode: no tiles, so one token map per photo; the variants of the tiled runs are all the same map."""
    gen = torch.Generator().manual_seed(a.seed)
    cat = lambda maps: torch.cat(maps, 0) if len(maps) > 1 else maps[0]  # noqa: E731
    feats, labs = [], []
    torch.cuda.reset_peak_memory_stats(device) if device != "cpu" else None
    t0, px, enc_s = time.time(), 0, 0.0
    for n, it in enumerate(loader(tr, a.workers, shuffle=True, generator=gen), 1):
        img = it["image"].to(device).float().div(255)
        lab = it["labels"].to(device)
        if device != "cpu":
            torch.cuda.synchronize(device)
        te = time.time()
        m = cat(st.tokens(img))
        if device != "cpu":
            torch.cuda.synchronize(device)
        enc_s += time.time() - te
        px += img.shape[-2] * img.shape[-1]
        idx = []
        for k in range(K):
            cand = (lab.reshape(-1) == k).nonzero()[:, 0]
            if len(cand):
                idx.append(cand[torch.randperm(len(cand), generator=gen)[:a.cells].to(device)])
        idx = torch.cat(idx)
        feats.append(m.flatten(1)[:, idx].t().half().cpu())
        labs.append(lab.reshape(-1)[idx].cpu())
        if n % 300 == 0 or n == len(tr):
            log(f"  train photos {n}/{len(tr)}, {(time.time() - t0) / n:.2f} s per photo (encoder {enc_s / n:.2f} s), cells {sum(len(x) for x in labs):,}")
    speed = {"encoder_megapixels_per_s": px / 1e6 / enc_s, "encoder_s_per_photo": enc_s / len(tr), "wall_s_per_photo": (time.time() - t0) / len(tr),
             "gpu_peak_gb": round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device != "cpu" else None}
    y = torch.cat(labs)
    log(f"training cells: {len(y):,}; encoder {speed['encoder_megapixels_per_s']:.1f} megapixels/s, peak GPU memory {speed['gpu_peak_gb']} GB")
    probe = fit_linear(torch.cat(feats), y, a.epochs, device, a.seed)
    del feats
    cm = {d: np.zeros((K, K)) for d in DOMAINS}
    cm05 = {d: np.zeros((K, K)) for d in DOMAINS} if scale != 1.0 else None
    with torch.no_grad():
        for n, it in enumerate(loader(va, a.workers), 1):
            img = it["image"].to(device).float().div(255)
            lg = logits_of(cat(st.tokens(img)), probe)
            cm[it["domain"]] += confusion(lg.argmax(0), it["labels"].to(device)).numpy()
            if cm05 is not None:
                l05 = it["labels05"].to(device)
                up = F.interpolate(lg[None], size=tuple(l05.shape), mode="bilinear", align_corners=False)[0].argmax(0)
                cm05[it["domain"]] += confusion(up, l05).numpy()

    def summarize(cm_by_dom):
        r = {}
        for d in DOMAINS:
            r[d] = dict(zip([LABELS[k] for k in range(K)], iou(cm_by_dom[d])))
            r[d]["mIoU"] = float(np.nanmean(list(r[d].values())))
        r["mean_of_domains"] = {k: float(np.nanmean([r[d][k] for d in DOMAINS])) for k in list(r[DOMAINS[0]])}
        r["he_mean"] = {k: float(np.nanmean([r[d][k] for d in ("he_ileum", "he_colon")])) for k in list(r[DOMAINS[0]])}
        return r

    s, s05 = summarize(cm), (summarize(cm05) if cm05 is not None else None)
    variants = ("raw_o0", "deb_o0", "raw_o50", "deb_o50")
    m = {"run": str(run_dir), "encoder": a.encoder, "layers": layers, "tile_px": 0, "um_per_px": a.um, "cell_um": a.um * p,
         "train_photos": len(tr), "val_photos": len(va), "training_cells": int(len(y)), "speed": speed, "template_rms": None,
         "iou": {v: s for v in variants}, "iou_on_0.5um_grid": {v: s05 for v in variants} if s05 is not None else None,
         "seam_ratio": {"raw": None, "deb": None}, "phase_cosine": {"raw": None, "deb": None},
         "border_accuracy_minus_inside": {"raw_o0": None, "deb_o0": None}, "direct": True, "finished": now()}
    write_json(run_dir / "metrics.json", m)
    f3 = lambda x: "–" if x is None or x != x else f"{x:.3f}"  # noqa: E731
    log(f"[direct] mIoU H&E {f3(s['he_mean']['mIoU'])} (ileum {f3(s['he_ileum']['mIoU'])}, colon {f3(s['he_colon']['mIoU'])}), IHC {f3(s['ihc']['mIoU'])}; "
        f"H&E crypt {f3(s['he_mean']['crypt'])}, gland {f3(s['he_mean']['gland'])}, edge {f3(s['he_mean']['edge'])}")
    return m


def summarize_all():
    runs = PROBE_DIR
    rows = []
    f3 = lambda x: "–" if x is None or x != x else f"{x:.3f}"  # noqa: E731
    for mf in sorted(runs.glob("*/probe_*/metrics.json")):
        m = json.loads(mf.read_text())
        if (mf.parent / "STATUS").read_text().split()[0] != "DONE" or "_smoke_" in mf.parent.name:
            continue
        for v in (("raw_o0",) if m.get("direct") else ("raw_o0", "deb_o0", "raw_o50", "deb_o50")):
            r = m["iou"][v]
            r5 = (m.get("iou_on_0.5um_grid") or {}).get(v)
            rows.append({"Encoder": m["encoder"], "Layers": " ".join(map(str, m["layers"])),
                         "Tile (px)": "whole photo" if m.get("direct") else m["tile_px"], "µm/px": m["um_per_px"],
                         "Tokens": "debiased" if v.startswith("deb") else "raw",
                         "Inference overlap": "–" if m.get("direct") else ("50 %" if v.endswith("o50") else "none"),
                         "mIoU H&E": f3(r["he_mean"]["mIoU"]), "mIoU ileum / colon / IHC": " / ".join(f3(r[d]["mIoU"]) for d in DOMAINS),
                         "H&E crypt / gland / edge IoU": " / ".join(f3(r["he_mean"][k]) for k in ("crypt", "gland", "edge")),
                         "mIoU H&E on the 0.5 µm/px grid": f3(r5["he_mean"]["mIoU"]) if r5 else (f3(r["he_mean"]["mIoU"]) if m["um_per_px"] == 0.5 else "–"),
                         "Seam ratio": f3(m["seam_ratio"][v[:3]]), "Phase cosine": f3(m["phase_cosine"][v[:3]]),
                         "Border − inside accuracy": f3(m["border_accuracy_minus_inside"].get(v)) if v.endswith("o0") else "–",
                         "Megapixels/s": f"{m['speed']['encoder_megapixels_per_s']:.1f}", "GPU GB": m["speed"]["gpu_peak_gb"],
                         "Photos train / val": f"{m['train_photos']} / {m['val_photos']}", "Run": f"`{mf.parent.name}`"})
    out = Path(CFG["paths"]["results"]) / "analysis" / "probe_summary.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"# Stage A probe: frozen tokens + one linear layer ({now()})\n\n"
                   "Classes: background, crypt, gland, edge (cell contains an instance outline). IoU over all cells of the validation "
                   "photos. Seam ratio 1.0 = no seam; phase cosine 1.0 = tokens do not depend on the tile offset.\n\n"
                   + (md_table(rows, list(rows[0].keys())) if rows else "no finished probe run") + "\n")
    print(out.read_text())
    print(f"written: {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--encoder", choices=list(CFG["encoders"]))
    ap.add_argument("--tile", type=int, default=448, help="tile side in px; 0 = direct: the whole photo in one encoder pass")
    ap.add_argument("--um", type=float, default=0.5, choices=(0.5, 1.0))
    ap.add_argument("--layers", type=int, nargs="*")
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--train-limit", type=int)
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--template-photos", type=int, default=150)
    ap.add_argument("--cells", type=int, default=128, help="training cells per class and photo")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tile-batch", type=int)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.summarize:
        summarize_all()
        return
    if not a.encoder:
        ap.error("--encoder is required")
    hf_env(CFG)
    name = f"probe_{a.encoder}_{'direct' if a.tile == 0 else f't{a.tile}'}_um{a.um:g}" + (f"_{a.tag}" if a.tag else "") + f"_{stamp()}"
    run_dir = PROBE_DIR / a.encoder / name
    run_dir.mkdir(parents=True)
    log = Log(run_dir / "run.log")
    set_status(run_dir, "RUNNING")
    try:
        run(a, run_dir, log)
        set_status(run_dir, "DONE")
        log("STATUS DONE")
    except BaseException:
        log("FAILED\n" + traceback.format_exc())
        set_status(run_dir, "FAILED")
        raise


if __name__ == "__main__":
    main()
