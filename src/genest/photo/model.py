"""PhotoModel: what every whole-photo instance model shares, and the interface it implements.

    loss, parts = model(img, target)     # training: img 3 x H x W uint8 or float in [0, 1], the photo at 0.5 µm/px
    dets = model.predict(img)            # inference: instances in the 0.5 µm/px frame of the photo

The WORKING image of every model is the whole photo at 1.0 µm/px (2 x 2 mean of the 0.5 µm/px photo), padded to a
multiple of 32 by repeating its edge. No photo is cropped or stretched, in training or at inference. Predictions are
brought back into the 0.5 µm/px frame of the ground truth once, at the end (`finish`).

A model (src/models/<model>/model.py) implements:
    loss(dimg, target) -> (total loss, {part: float})
        dimg: 1 x 3 x Hp x Wp in [0, 1]; target: 'masks' N x Hp x Wp uint8 (padded with 0), 'boxes' N x 4
        (x1, y1, x2, y2, working pixels), 'labels' N (0 Crypt, 1 Gland), 'size' (Hd, Wd) = the photo without padding
    raw(dimg, size, min_score, max_det) -> dict of numpy arrays (the GPU part of a prediction)
    finish(raw, min_score) -> [{'score', 'label' (0 Crypt, 1 Gland), 'mask' (bool, cropped to its box), 'x1', 'y1'}]
        a static method (it runs in CPU threads); raw['size'] = (H, W) of the photo is added by predict_raw
    backbone_prefixes: parameter-name prefixes of a pretrained backbone (trained at lr x backbone_mult)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 2                                   # Crypt (category 1), Gland (category 2)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
NO_DECAY = ("queries_", "level_embed", "position_bias_table", "position_embeddings")   # besides biases and normalization weights


def tight(score, label, up, x0, y0, h, w):
    """A mask `up` (bool) whose top-left pixel is (x0, y0) of an h x w photo -> detection cropped to the photo and to
    the mask's own box, or None if nothing is left. Plain ints and floats: these go into JSON files."""
    up = up[: max(0, h - y0), : max(0, w - x0)]
    if up.size == 0:
        return None
    ys, xs = up.any(1).nonzero()[0], up.any(0).nonzero()[0]
    if len(ys) == 0:
        return None
    return {"score": float(score), "label": int(label), "mask": up[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1], "x1": int(x0) + int(xs[0]), "y1": int(y0) + int(ys[0])}


class PhotoModel(nn.Module):
    backbone_prefixes = ()

    def __init__(self, max_det=300):
        super().__init__()
        self.max_det = max_det

    # ---- parameters -------------------------------------------------------------------------------------------------
    def param_groups(self, lr, weight_decay, backbone_mult=0.1):
        """AdamW groups: no weight decay on biases, normalization weights and embeddings; the pretrained backbone gets
        lr x backbone_mult."""
        groups = {}
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            bb = bool(self.backbone_prefixes) and n.startswith(self.backbone_prefixes)
            nd = p.ndim <= 1 or any(k in n for k in NO_DECAY)
            groups.setdefault((bb, nd), []).append(p)
        return [dict(params=ps, lr=lr * (backbone_mult if bb else 1.0), weight_decay=0.0 if nd else weight_decay,
                     name=("backbone" if bb else "new") + ("_nodecay" if nd else ""))
                for (bb, nd), ps in sorted(groups.items())]

    def trainable_state(self):
        """State to checkpoint: every parameter that is trained. Buffers (fixed batch-normalization statistics) are
        not saved: they are what the model is built with."""
        return {n: p.detach() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state):
        own = dict(self.named_parameters())
        missing = [n for n, p in own.items() if p.requires_grad and n not in state]
        extra = [n for n in state if n not in own]
        if missing or extra:
            raise RuntimeError(f"checkpoint does not fit the model: missing {missing[:5]}, unexpected {extra[:5]}")
        with torch.no_grad():
            for n, v in state.items():
                own[n].copy_(v.to(own[n]))

    # ---- geometry ---------------------------------------------------------------------------------------------------
    @staticmethod
    def to_float(img):
        return img.float().div(255) if img.dtype == torch.uint8 else img.float()

    @staticmethod
    def grids(img):
        """img: 3 x H x W in [0, 1] at 0.5 µm/px -> (working image 1 x 3 x Hp x Wp at 1.0 µm/px, padded to 32, (Hd, Wd))."""
        h, w = img.shape[-2:]
        x = F.pad(img[None], (0, w % 2, 0, h % 2), mode="replicate")
        dimg = F.avg_pool2d(x, 2)                                        # 1.0 µm/px
        hd, wd = dimg.shape[-2:]
        return F.pad(dimg, (0, (-wd) % 32, 0, (-hd) % 32), mode="replicate"), (hd, wd)

    # ---- training and inference -------------------------------------------------------------------------------------
    def forward(self, img, target, generator=None):
        """Training step on one photo. target: {'masks': N x Hd x Wd uint8, 'boxes': N x 4, 'labels': N}, on the
        working grid (data.instance_targets). -> (total loss, {part: value}). `generator` is not used (the foundation
        model draws its tile offset from it; kept so that both are called the same way)."""
        dimg, (hd, wd) = self.grids(self.to_float(img))
        masks = F.pad(target["masks"], (0, dimg.shape[-1] - wd, 0, dimg.shape[-2] - hd))
        return self.loss(dimg, {"masks": masks, "boxes": target["boxes"], "labels": target["labels"], "size": (hd, wd)})

    @torch.no_grad()
    def predict_raw(self, img, min_score=0.001, max_det=None):
        """The network part of a prediction (GPU) -> dict of numpy arrays for finish()."""
        img = self.to_float(img)
        dimg, size = self.grids(img)
        raw = self.raw(dimg, size, min_score, max_det or self.max_det)
        raw["size"] = tuple(int(v) for v in img.shape[-2:])
        return raw

    def predict(self, img, min_score=0.001, max_det=None):
        """One photo -> instances in the 0.5 µm/px frame (see finish)."""
        return self.finish(self.predict_raw(img, min_score, max_det), min_score)
