"""Shared pieces of training and scoring in src/models/fm: model construction from run settings, weight averaging (EMA),
checkpoints, whole-photo prediction and the protocol-v3 metrics (genest.evaluation, the project's evaluator).

Selection score of every src/models/fm run: mask AP50:95 + box AP50:95, each the mean of the two classes, over
all validation photos. Boxes are the tight boxes of the predicted masks for every head (Mask2Former predicts no boxes).
"""
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import common  # noqa: F401 - puts src/ on the path (genest)
from data import WholeImages, loader
from genest import evaluation as ge
from model import InstanceModel

MODEL_KEYS = ("encoder", "tile", "head", "layers", "um_enc", "um_coarse", "no_tokens", "no_stem", "m2f_init", "control", "overlap_eval", "mask_size",
              "lora_rank", "lora_alpha", "lora_dropout", "enc_chunk", "um_dec", "unfreeze_from", "adapter")


def lora_settings(s):
    """The LoRA block of run settings -> dict for the encoder, or None (a run without these keys has a frozen encoder)."""
    if not s.get("lora_rank"):
        return None
    return dict(rank=int(s["lora_rank"]), alpha=float(s.get("lora_alpha") or s["lora_rank"]), dropout=float(s.get("lora_dropout") or 0.0))


def build_model(cfg, s):
    """s: dict with MODEL_KEYS (the `settings` block of a run_config.yaml; the LoRA keys may be absent: frozen encoder)."""
    return InstanceModel(cfg, encoder=s["encoder"], tile=s["tile"], head=s["head"], layers=s["layers"], um_enc=s["um_enc"],
                         use_tokens=not s["no_tokens"], use_stem=not s["no_stem"], m2f_init=s["m2f_init"], control=s["control"],
                         overlap_eval=s["overlap_eval"], mask_size=s.get("mask_size", 28), um_coarse=s.get("um_coarse"),
                         lora=lora_settings(s), enc_chunk=s.get("enc_chunk") or 16, um_dec=s.get("um_dec") or 1.0,
                         unfreeze_from=s.get("unfreeze_from") or None, adapter=s.get("adapter") or "light")


def model_name(s):
    """Name of a run's model; the image set is part of it unless it is the raw RGB set (as the runs before had it)."""
    var = f"_{s['variant']}" if s.get("variant", "raw") != "raw" else ""
    if s["control"]:
        return f"ctrl_{s['control']}{var}"
    tile = "direct" if not s["tile"] else f"t{s['tile']}"
    extra = ("_notok" if s["no_tokens"] else "") + ("_nostem" if s["no_stem"] else "") + (f"_m{s['mask_size']}" if s.get("mask_size", 28) != 28 else "")
    extra += "_vitad" if (s.get("adapter") or "light") == "vit" else ""                # the ViT-Adapter-style adapter
    um = f"{s['um_enc']:g}" + (f"+{s['um_coarse']:g}" if s.get("um_coarse") else "") + (f"_dec{s['um_dec']:g}" if (s.get("um_dec") or 1.0) != 1.0 else "")
    lora = f"_lora{int(s['lora_rank'])}" if s.get("lora_rank") else ""
    lora += f"_ft{int(s['unfreeze_from'])}" if s.get("unfreeze_from") else ""        # encoder blocks ft<k> .. depth trained
    return f"{s['encoder']}_{tile}_um{um}_{s['head']}{extra}{lora}{var}"


class EMA:
    """Exponential moving average of the trained parameters; the averaged weights are the ones validated and saved as
    best. decay ramps up from 0 (d = decay * (1 - exp(-updates / tau))), so early validations are not held back."""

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


def gt_file(cfg, split):
    return WholeImages(cfg, split, limit=1).gt_path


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
def predict_photos(model, ds, device, workers=8, overlap=None, phase=None, min_score=0.001, max_det=300, log=None, every=100, threads=8):
    """Whole photos of a WholeImages dataset -> COCO results in the 0.5 µm/px frame (the ground truth's frame).
    The GPU runs the network photo by photo; mask pasting and run-length encoding run in `threads` CPU threads."""
    model.eval()
    futures, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for n, it in enumerate(loader(ds, workers), 1):
            raw = model.predict_raw(it["image"].to(device), min_score=min_score, max_det=max_det, overlap=overlap, phase=phase)
            futures.append(pool.submit(_results, model, raw, it["image_id"], min_score))
            while sum(not f.done() for f in futures) > 4 * threads:       # do not let raw outputs pile up in memory
                time.sleep(0.01)
            if log and (n % every == 0 or n == len(ds)):
                log(f"  predicted {n}/{len(ds)} photos, {(time.time() - t0) / n:.2f} s per photo")
        dets = [d for f in futures for d in f.result()]
    return dets


def score_dets(gt, dets, img_ids=None, nb=1, seed=0):
    """genest.evaluation.score + the selection score of src/models/fm. nb: bootstrap draws (1 = point values only)."""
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
