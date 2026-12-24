"""Mask2Former with its own Swin-T backbone (Hugging Face transformers, COCO-instance weights) on whole photos: the
model of src/models/mask2former.

The working image is the whole photo at 1.0 µm/px (genest.photo.model.PhotoModel); the library's image processor is
not used, so nothing is resized or cropped. Classes: Crypt and Gland (the class layer is new); 200 object queries.
The backbone runs in mixed precision on a GPU; the pixel decoder, the transformer decoder, the Hungarian matching and
the losses run in float32: their position embeddings and sampling positions lose up to a whole cell in bfloat16 on a
large photo.

Prediction: per query a class score and a mask-logit map at stride 4 of the working image; `finish` enlarges each
positive region 8 x into the 0.5 µm/px frame of the photo (a logit cell (y, x) covers photo pixels [8y, 8y + 8));
score = class probability x mean mask probability. No duplicate removal (as the model is defined).
"""
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn

from genest.photo.common import hf_offline
from genest.photo.model import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, PhotoModel, tight
from genest.photo.train import Spec


def local_snapshot(cfg):
    """Folder of the pinned files in the local Hugging Face cache (error if they are not there)."""
    from huggingface_hub import snapshot_download
    w = cfg["weights"]
    return Path(snapshot_download(w["repo"], revision=w["revision"], allow_patterns=list(w["files"]), local_files_only=True,
                                  cache_dir=str(Path(cfg["paths"]["hf_home"]) / "hub")))


class Shim(nn.Module):
    """Stands in for the backbone inside the library's model: returns the feature maps computed beforehand."""

    def __init__(self):
        super().__init__()
        self.feats = None

    def forward(self, x):
        return self.feats


class Mask2FormerPhoto(PhotoModel):
    backbone_prefixes = ("backbone.",)                                  # the Swin backbone: lr x backbone_mult

    def __init__(self, cfg, max_det=300, queries=200):
        super().__init__(max_det)
        hf_offline(cfg["paths"]["hf_home"])
        from transformers import Mask2FormerForUniversalSegmentation
        names = ["Crypt", "Gland"]
        m = Mask2FormerForUniversalSegmentation.from_pretrained(local_snapshot(cfg), num_labels=NUM_CLASSES, id2label=dict(enumerate(names)),
                                                                label2id={c: i for i, c in enumerate(names)}, ignore_mismatched_sizes=True)
        self.backbone = m.model.pixel_level_module.encoder               # the checkpoint's own Swin backbone, run by us
        m.model.pixel_level_module.encoder = Shim()                      # the decoders get the feature maps we hand them
        tm = m.model.transformer_module
        for name in ("queries_embedder", "queries_features"):            # more object queries than the checkpoint has
            old = getattr(tm, name).weight.detach()
            if old.shape[0] != queries:
                g = torch.Generator().manual_seed(0)
                idx = torch.arange(queries) % old.shape[0]
                w = old[idx] + (0.01 * old.std() * torch.randn(queries, old.shape[1], generator=g)) * (torch.arange(queries) >= old.shape[0])[:, None]
                new = nn.Embedding(queries, old.shape[1])
                with torch.no_grad():
                    new.weight.copy_(w)
                setattr(tm, name, new)
        m.config.num_queries = queries
        self.m2f = m
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def run(self, dimg, aux=False):
        with torch.autocast(dimg.device.type, dtype=torch.bfloat16, enabled=dimg.is_cuda):
            maps = self.backbone((dimg - self.mean) / self.std).feature_maps
        with torch.autocast(dimg.device.type, enabled=False):
            self.m2f.model.pixel_level_module.encoder.feats = SimpleNamespace(feature_maps=[f.float() for f in maps])
            pm = torch.ones((1, dimg.shape[2], dimg.shape[3]), dtype=torch.long, device=dimg.device)
            return self.m2f(pixel_values=dimg.float(), pixel_mask=pm, output_auxiliary_logits=aux)   # aux: predictions of every decoder layer

    def loss(self, dimg, target):
        out = self.run(dimg, aux=True)
        if not out.auxiliary_logits:
            raise RuntimeError("Mask2Former returned no auxiliary predictions: the deep supervision would be lost")
        with torch.autocast(dimg.device.type, enabled=False):          # Hungarian matching and the losses in full precision
            aux = [{k: v.float() for k, v in a.items()} for a in out.auxiliary_logits]
            ld = self.m2f.get_loss_dict(masks_queries_logits=out.masks_queries_logits.float(), class_queries_logits=out.class_queries_logits.float(),
                                        mask_labels=[target["masks"].float()], class_labels=[target["labels"].long()], auxiliary_predictions=aux)
            total = self.m2f.get_loss(ld)
        return total, {k.replace("loss_", ""): float(v) for k, v in ld.items() if k in ("loss_cross_entropy", "loss_mask", "loss_dice")}

    def raw(self, dimg, size, min_score, max_det):
        out = self.run(dimg)
        probs = out.class_queries_logits.float().softmax(-1)[0, :, :-1]                     # Q x K (no-object dropped)
        logits = out.masks_queries_logits.float()[0]                                        # Q x h x w (stride 4 of the working image)
        sc, idx = probs.flatten().topk(min(max_det, probs.numel()))
        q, lab = idx // NUM_CLASSES, idx % NUM_CLASSES
        return {"scores": sc.cpu().numpy(), "labels": lab.cpu().numpy(), "logits": logits[q].cpu().numpy()}   # scores still to be multiplied by mask quality

    @staticmethod
    def finish(raw, min_score=0.001):
        h, w = raw["size"]
        dets = []
        for j in range(len(raw["scores"])):
            lg = raw["logits"][j]
            pos = lg > 0
            if not pos.any():
                continue
            score = float(raw["scores"][j]) * float((1.0 / (1.0 + np.exp(-lg[pos].astype(np.float64)))).mean())
            if score < min_score:
                continue
            ys, xs = np.flatnonzero(pos.any(1)), np.flatnonzero(pos.any(0))
            ya, yb, xa, xb = max(0, ys[0] - 1), min(lg.shape[0], ys[-1] + 2), max(0, xs[0] - 1), min(lg.shape[1], xs[-1] + 2)
            up = cv2.resize(np.ascontiguousarray(lg[ya:yb, xa:xb]), None, fx=8, fy=8, interpolation=cv2.INTER_LINEAR) > 0
            d = tight(score, raw["labels"][j], up, 8 * int(xa), 8 * int(ya), h, w)
            if d is not None:
                dets.append(d)
        return dets


def build(cfg, s):
    m = (s or {}).get("model") or cfg["model"]
    return Mask2FormerPhoto(cfg, max_det=m["max_det"], queries=m["queries"])


SPEC = Spec(Path(__file__).resolve().parent, arch="swin_t", title="Mask2Former Swin-T (Hugging Face, COCO-instance weights)", build=build)
