#!/usr/bin/env python
"""Do tokens of TWO encoder scales together beat each scale alone?

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/probes/probe_two_scales.py --encoder hibou_l --tile 448 --device 0

Why: a 448 px tile at 0.5 µm/px sees 224 µm, so a crypt (median 216 µm, 90th percentile 449 µm) is often cut by a
tile border and the encoder never sees it whole. The same tile at 1.0 µm/px sees 448 µm. Here both are computed for every photo:
  fine    tiles of --tile px on the photo at 0.5 µm/px, stitched (as the instance model does now);
  coarse  tiles of --tile px on the photo at 1.0 µm/px (2 x 2 averaging), stitched, then placed by position on the
          fine token grid (model.resample_tokens);
  both    the two token vectors of a cell side by side (channels concatenated).
One linear layer per variant is fitted on the same training cells (background / crypt / gland / edge, as probe_tokens.py)
and scored on all cells of the 245 validation photos, on the 0.5 µm/px cell grid, without and with 50 % tile overlap.
Run folder runs/fm/v3/probe/<encoder>/probe2_<encoder>_t<tile>[_tag]_<stamp>/: STATUS, run.log, run_config.yaml, metrics.json.
"""
import argparse
import importlib
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]                # src/models/fm: common, data, engine, ...
from common import Log, code_sha256, hf_env, load_config, now, set_status, stamp, write_json, write_versions
from data import LABELS, WholeImages, loader
from model import resample_tokens

P = importlib.import_module("probe_tokens")               # fit_linear, logits_of, confusion, iou of the main probe
CFG = load_config()
DOMAINS = ("he_ileum", "he_colon", "ihc")
K = len(LABELS)


def half(img):
    """3 x H x W in [0, 1] at 0.5 µm/px -> the photo at 1.0 µm/px (2 x 2 averaging, as the instance model's decoder image)."""
    h, w = img.shape[-2:]
    return F.avg_pool2d(F.pad(img[None], (0, w % 2, 0, h % 2), mode="replicate"), 2)[0]


def two_scales(st, img, overlap, phase, gen, patch):
    """-> (fine C x hp x wp, coarse placed on the fine grid C x hp x wp)."""
    fine = st.tokens(img, overlap=overlap, phase=phase, generator=gen)[0]
    coarse = st.tokens(half(img), overlap=overlap, phase=phase, generator=gen)[0]
    up = resample_tokens(coarse[None], 2 * patch, patch, tuple(fine.shape[-2:]))[0]      # coarse token = 2 x patch px of the fine image
    return fine, up


def run(a, run_dir, log):
    from encoders import Encoder
    from stitch import Stitcher
    device = f"cuda:{a.device}"
    e = CFG["encoders"][a.encoder]
    p = e["patch"]
    enc = Encoder(CFG, a.encoder).to(device)
    st = Stitcher(enc, tile=a.tile, tile_batch=64 if a.tile <= 448 else 16)
    tr = WholeImages(CFG, "train", limit=a.train_limit, patch=p)
    va = WholeImages(CFG, "val", limit=a.val_limit, patch=p)
    c = enc.dim
    (run_dir / "run_config.yaml").write_text(yaml.safe_dump({
        "stage": "probe, two encoder scales", "encoder": a.encoder, "tile_px": a.tile, "fine_um": 0.5, "coarse_um": 1.0,
        "train_photos": len(tr), "val_photos": len(va), "cells_per_class_per_photo": a.cells, "epochs": a.epochs, "seed": a.seed,
        "command": " ".join(sys.argv), "code_sha256": code_sha256()}, sort_keys=False))
    write_versions(run_dir / "versions.txt")
    log(f"two-scale probe: encoder {a.encoder}, tile {a.tile} px; fine = 0.5 µm/px (field of view {a.tile * 0.5:.0f} µm), "
        f"coarse = 1.0 µm/px ({a.tile:.0f} µm); train {len(tr)} / val {len(va)} photos")
    gen = torch.Generator().manual_seed(a.seed)
    feats, labs, t0 = [], [], time.time()
    for n, it in enumerate(loader(tr, a.workers, shuffle=True, generator=gen), 1):
        img = it["image"].to(device).float().div(255)
        lab = it["labels"].to(device)
        fine, up = two_scales(st, img, 0.0, "random", gen, p)
        idx = []
        for k in range(K):
            cand = (lab.reshape(-1) == k).nonzero()[:, 0]
            if len(cand):
                idx.append(cand[torch.randperm(len(cand), generator=gen)[:a.cells].to(device)])
        idx = torch.cat(idx)
        feats.append(torch.cat([fine.flatten(1)[:, idx], up.flatten(1)[:, idx]], 0).t().half().cpu())
        labs.append(lab.reshape(-1)[idx].cpu())
        if n % 300 == 0 or n == len(tr):
            log(f"  train photos {n}/{len(tr)}, {(time.time() - t0) / n:.2f} s per photo, cells {sum(len(x) for x in labs):,}")
    x, y = torch.cat(feats), torch.cat(labs)
    del feats
    cols = {"fine": slice(0, c), "coarse": slice(c, 2 * c), "both": slice(0, 2 * c)}
    probes = {}
    for v, sl in cols.items():
        t1 = time.time()
        probes[v] = P.fit_linear(x[:, sl], y, a.epochs, device, a.seed)
        log(f"linear probe [{v}] fitted on {len(y):,} cells x {sl.stop - sl.start} channels in {time.time() - t1:.0f} s")
    del x
    cms = {(v, o): {d: np.zeros((K, K)) for d in DOMAINS} for v in cols for o in ("o0", "o50")}
    with torch.no_grad():
        for n, it in enumerate(loader(va, a.workers), 1):
            img = it["image"].to(device).float().div(255)
            lab = it["labels"].to(device)
            for ov, key in ((0.0, "o0"), (0.5, "o50")):
                fine, up = two_scales(st, img, ov, None, None, p)
                maps = {"fine": fine, "coarse": up, "both": torch.cat([fine, up], 0)}
                for v in cols:
                    cms[(v, key)][it["domain"]] += P.confusion(P.logits_of(maps[v], probes[v]).argmax(0), lab).numpy()
            if n % 60 == 0 or n == len(va):
                log(f"  validation photos {n}/{len(va)}")

    def summarize(cm_by_dom):
        r = {}
        for d in DOMAINS:
            r[d] = dict(zip([LABELS[k] for k in range(K)], P.iou(cm_by_dom[d])))
            r[d]["mIoU"] = float(np.nanmean(list(r[d].values())))
        r["he_mean"] = {k: float(np.nanmean([r[d][k] for d in ("he_ileum", "he_colon")])) for k in list(r[DOMAINS[0]])}
        return r

    m = {"run": str(run_dir), "encoder": a.encoder, "tile_px": a.tile, "train_photos": len(tr), "val_photos": len(va), "training_cells": int(len(y)),
         "iou": {f"{v}_{o}": summarize(cms[(v, o)]) for v in cols for o in ("o0", "o50")}, "finished": now()}
    write_json(run_dir / "metrics.json", m)
    for o in ("o0", "o50"):
        for v in cols:
            r = m["iou"][f"{v}_{o}"]
            log(f"[{v:6s} {'50 % overlap' if o == 'o50' else 'no overlap  '}] H&E mIoU {r['he_mean']['mIoU']:.3f} (ileum {r['he_ileum']['mIoU']:.3f}, colon {r['he_colon']['mIoU']:.3f}), "
                f"IHC mIoU {r['ihc']['mIoU']:.3f}; H&E crypt {r['he_mean']['crypt']:.3f}, gland {r['he_mean']['gland']:.3f}, edge {r['he_mean']['edge']:.3f}; "
                f"IHC crypt {r['ihc']['crypt']:.3f}, gland {r['ihc']['gland']:.3f}")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", choices=list(CFG["encoders"]), default="hibou_l")
    ap.add_argument("--tile", type=int, default=448)
    ap.add_argument("--device", default="0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--train-limit", type=int)
    ap.add_argument("--val-limit", type=int)
    ap.add_argument("--cells", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    hf_env(CFG)
    run_dir = P.PROBE_DIR / a.encoder / (f"probe2_{a.encoder}_t{a.tile}" + (f"_{a.tag}" if a.tag else "") + f"_{stamp()}")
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
