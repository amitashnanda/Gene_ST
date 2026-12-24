"""Shared pieces of training and scoring of the whole-photo models: weight averaging (EMA), checkpoints, prediction of
whole photos and the protocol-v3 metrics (genest.evaluation, the project's evaluator).

Selection score of every run: mask AP50:95 + box AP50:95, each the mean of the two classes, over all validation
photos. Boxes are the tight boxes of the predicted masks for every model.
"""
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from genest import evaluation as ge

from .data import loader


class EMA:
    """Exponential moving average of the trained parameters; the averaged weights are the ones validated and saved.
    decay ramps up from 0 (d = decay * (1 - exp(-updates / tau))), so early validations are not held back."""

    def __init__(self, model, decay=0.999, tau=500.0):
        self.decay, self.tau, self.updates = decay, tau, 0
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].mul_(d).add_(p.detach(), alpha=1 - d)

    @torch.no_grad()
    def swap(self, model):
        """Exchange the model's trained parameters with the averaged ones (call again to undo)."""
        for n, p in model.named_parameters():
            if n in self.shadow:
                tmp = p.detach().clone()
                p.copy_(self.shadow[n])
                self.shadow[n].copy_(tmp)


def save_atomic(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def cpu_state(state):
    return {k: v.detach().cpu().clone() for k, v in state.items()}


def _results(model, raw, image_id, min_score):
    """CPU part of one photo: masks into the 0.5 µm/px frame -> COCO results."""
    h, w = raw["size"]
    out = []
    for d in model.finish(raw, min_score):
        rle = ge.rle_from_crop(d["mask"], d["x1"], d["y1"], h, w)
        if rle is None:
            continue
        mh, mw = d["mask"].shape
        out.append({"image_id": int(image_id), "category_id": d["label"] + 1, "segmentation": rle,
                    "bbox": [float(d["x1"]), float(d["y1"]), float(mw), float(mh)], "score": float(d["score"])})
    return out


@torch.no_grad()
def predict_photos(model, ds, device, workers=8, min_score=0.001, max_det=None, log=None, every=100, threads=8):
    """Whole photos of a WholeImages dataset -> COCO results in the 0.5 µm/px frame (the ground truth's frame).
    The GPU runs the network photo by photo; mask pasting and run-length encoding run in `threads` CPU threads.
    max_det: instances per photo at most (default: the model's own setting, config.yaml model.max_det = 300)."""
    model.eval()
    futures, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for n, it in enumerate(loader(ds, workers), 1):
            raw = model.predict_raw(it["image"].to(device), min_score=min_score, max_det=max_det)
            futures.append(pool.submit(_results, model, raw, it["image_id"], min_score))
            while sum(not f.done() for f in futures) > 4 * threads:       # do not let raw outputs pile up in memory
                time.sleep(0.01)
            if log and (n % every == 0 or n == len(ds)):
                log(f"  predicted {n}/{len(ds)} photos, {(time.time() - t0) / n:.2f} s per photo")
        dets = [d for f in futures for d in f.result()]
    return dets


def score_dets(gt, dets, img_ids=None, nb=1, seed=0):
    """genest.evaluation.score + the selection score. nb: bootstrap draws (1 = point values only)."""
    m = ge.score(gt, dets, img_ids, nb=max(1, nb), seed=seed)
    a = m["domains"]["all"]["classes"]
    mask = float(np.nanmean([a[c]["mask"]["AP"] for c in a]))
    box = float(np.nanmean([a[c]["box"]["AP"] for c in a]))
    m["selection_fm"] = {"name": "mask AP50:95 + box AP50:95 (mean of classes) over all validation photos",
                         "value": mask + box, "mask": mask, "box": box}
    return m


def brief(m):
    """The few numbers logged at every validation."""
    out = {"selection": m["selection_fm"]["value"], "mask_all": m["selection_fm"]["mask"], "box_all": m["selection_fm"]["box"],
           "primary": m.get("primary", {}).get("value"), "n_detections": m["n_detections"]}
    for d in ("he_ileum", "he_colon", "ihc"):
        if d in m["domains"]:
            for c in ("Crypt", "Gland"):
                out[f"{c.lower()}_{d}"] = m["domains"][d]["classes"][c]["mask"]["AP"]
    return out
