"""U-Net with a ResNet-50 encoder (ImageNet weights) on whole photos: the model of src/models/unet. A semantic method on
the working image of every whole-photo model: the whole photo at 1.0 µm/px (genest.photo.model.PhotoModel).

Four classes per pixel: background, crypt, gland, boundary = a band of 3 px INSIDE every instance edge, so that
touching objects come apart (semantic_target). Instances = connected components of the crypt pixels and of the gland
pixels (>= 30 px), each grown back over its boundary band; score = mean probability of its class inside the component
(semantic_instances, on the CPU in `finish`). A working pixel (y, x) covers photo pixels [2y, 2y + 2) x [2x, 2x + 2).

Encoder: torchvision ResNet-50; its batch-normalization layers keep their ImageNet statistics (one photo per step).
Decoder: as segmentation_models_pytorch's U-Net (channels 256-128-64-32-16, nearest upsampling, two 3 x 3
convolutions per level, skip connections from the encoder), with group normalization in place of batch normalization.
Loss: cross-entropy + multi-class Dice (the formula of smp.losses.DiceLoss), on the photo itself (the padding to a
multiple of 32 is left out). Mixed precision on a GPU; the loss in float32.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from genest.photo.common import sha256
from genest.photo.model import IMAGENET_MEAN, IMAGENET_STD, PhotoModel, tight
from genest.photo.train import Spec


def semantic_target(masks, labels, size, band=3):
    """Instance masks -> the class of every working pixel: 0 background, 1 crypt, 2 gland, 3 boundary = the pixels of
    an instance within `band` pixels of its edge. masks: N x H x W (uint8 or bool), labels: N (0 Crypt, 1 Gland),
    size: (h, w) = the photo without the padding. Where instances overlap, the first one counts. -> h x w int64."""
    h, w = size
    m = masks[:, :h, :w]
    if m.shape[0] == 0:
        return torch.zeros((h, w), dtype=torch.long, device=masks.device)
    covered = m.amax(0) > 0
    first = m.argmax(0)                                              # index of the first instance that covers the pixel
    idm = torch.where(covered, first + 1, torch.zeros_like(first)).float()[None, None]
    sem = torch.where(covered, labels.long()[first] + 1, torch.zeros_like(first))
    k = 2 * band + 1
    mx = F.max_pool2d(idm, k, 1, band)                               # another id (or background) within `band` pixels?
    mn = -F.max_pool2d(-idm, k, 1, band)
    sem[((mx != idm) | (mn != idm))[0, 0] & covered] = 3
    return sem


def semantic_instances(argmax, prob, min_score=0.001, max_det=300, band=3, min_px=30):
    """The class map -> instances on the same grid: connected
    components (8-neighbourhood) of the crypt pixels and of the gland pixels with at least `min_px` pixels; each
    component is grown by `band` pixels over boundary pixels and pixels of its own class; score = mean probability of
    its class inside the component. argmax: H x W uint8 (0-3); prob: 2 x H x W (crypt, gland).
    -> the `max_det` highest-scored [(score, label 0|1, x0, y0, mask bool (cropped))], best first."""
    H, W = argmax.shape
    kern = np.ones((2 * band + 1, 2 * band + 1), np.uint8)
    found, maps = [], {}
    for c in (1, 2):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((argmax == c).astype(np.uint8), connectivity=8)
        maps[c] = lab
        for i in range(1, n):
            x, y, bw, bh, area = (int(v) for v in stats[i])
            if area < min_px:
                continue
            inner = lab[y:y + bh, x:x + bw] == i
            score = float(prob[c - 1][y:y + bh, x:x + bw][inner].astype(np.float32).mean())
            if score >= min_score:
                found.append((score, c, i, x, y, bw, bh))
    found.sort(key=lambda t: -t[0])
    out = []
    for score, c, i, x, y, bw, bh in found[:max_det]:
        x0, y0, x1, y1 = max(0, x - band - 1), max(0, y - band - 1), min(W, x + bw + band + 1), min(H, y + bh + band + 1)
        am = argmax[y0:y1, x0:x1]
        grown = (cv2.dilate((maps[c][y0:y1, x0:x1] == i).astype(np.uint8), kern) > 0) & ((am == c) | (am == 3))
        out.append((score, c - 1, x0, y0, grown))
    return out


class UNetPhoto(PhotoModel):
    backbone_prefixes = ("backbone.",)                                  # the ResNet-50 encoder: lr x backbone_mult

    def __init__(self, cfg, max_det=300, band=3, min_px=30):
        super().__init__(max_det)
        import torchvision
        from safetensors.torch import load_file
        w = cfg["weights"]
        f = Path(w["file"])
        if not f.is_file() or sha256(f) != w["sha256"]:
            raise FileNotFoundError(f"{f}: ImageNet weights of the U-Net's ResNet-50 are missing or differ from the recorded sha256")
        r = torchvision.models.resnet50(weights=None)
        missing, unexpected = r.load_state_dict(load_file(str(f)), strict=False)
        if unexpected or any(not k.endswith("num_batches_tracked") for k in missing):
            raise RuntimeError(f"{f} does not fit torchvision's ResNet-50: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.backbone = nn.ModuleDict(dict(conv1=r.conv1, bn1=r.bn1, layer1=r.layer1, layer2=r.layer2, layer3=r.layer3, layer4=r.layer4))
        gn = lambda c: nn.GroupNorm(max(1, min(32, c // 4)), c)  # noqa: E731
        block = lambda cin, cout: nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), gn(cout), nn.ReLU(inplace=True),  # noqa: E731
                                                nn.Conv2d(cout, cout, 3, padding=1, bias=False), gn(cout), nn.ReLU(inplace=True))
        self.dec = nn.ModuleList([block(2048 + 1024, 256), block(256 + 512, 128), block(128 + 256, 64), block(64 + 64, 32), block(32, 16)])
        self.classify = nn.Conv2d(16, 4, 3, padding=1)
        for m in self.dec.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="relu")
        nn.init.xavier_uniform_(self.classify.weight)
        nn.init.zeros_(self.classify.bias)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.band, self.min_px = band, min_px

    def train(self, mode=True):
        super().train(mode)
        for mod in self.backbone.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()                                               # ImageNet statistics stay (one photo per step)
        return self

    def logits(self, dimg):
        """dimg: 1 x 3 x H x W in [0, 1], H and W multiples of 32 -> 1 x 4 x H x W class scores (float32)."""
        b = self.backbone
        with torch.autocast(dimg.device.type, dtype=torch.bfloat16, enabled=dimg.is_cuda):
            f1 = F.relu(b["bn1"](b["conv1"]((dimg - self.mean) / self.std)))           # stride 2
            f2 = b["layer1"](F.max_pool2d(f1, 3, 2, 1))                                 # 4
            f3 = b["layer2"](f2)                                                        # 8
            f4 = b["layer3"](f3)                                                        # 16
            d = b["layer4"](f4)                                                         # 32
            for blk, skip in zip(self.dec, (f4, f3, f2, f1, None)):
                d = F.interpolate(d, scale_factor=2, mode="nearest")
                d = blk(d if skip is None else torch.cat([d, skip], 1))
            out = self.classify(d)
        return out.float()

    def loss(self, dimg, target):
        h, w = target["size"]
        y = semantic_target(target["masks"], target["labels"], (h, w), self.band)[None]
        lg = self.logits(dimg)[..., :h, :w]
        ce = F.cross_entropy(lg, y)
        p = lg.softmax(1)
        onehot = F.one_hot(y, 4).permute(0, 3, 1, 2).to(p.dtype)
        dice = 1.0 - 2.0 * (p * onehot).sum((0, 2, 3)) / (p + onehot).sum((0, 2, 3)).clamp_min(1e-7)
        dice = (dice * (onehot.sum((0, 2, 3)) > 0)).mean()                              # classes absent from the photo count as 0
        return ce + dice, {"cross_entropy": float(ce), "dice": float(dice)}

    def raw(self, dimg, size, min_score, max_det):
        p = self.logits(dimg)[0, :, :size[0], :size[1]].softmax(0)                      # the photo, padding cut off
        return {"argmax": p.argmax(0).to(torch.uint8).cpu().numpy(), "prob": p[1:3].half().cpu().numpy(),
                "max_det": int(max_det), "band": int(self.band), "min_px": int(self.min_px)}

    @staticmethod
    def finish(raw, min_score=0.001):
        h, w = raw["size"]
        dets = []
        for score, label, x0, y0, m in semantic_instances(raw["argmax"], raw["prob"], min_score, raw["max_det"], raw["band"], raw["min_px"]):
            d = tight(score, label, np.repeat(np.repeat(m, 2, 0), 2, 1), 2 * x0, 2 * y0, h, w)   # working pixel -> 2 x 2 photo pixels
            if d is not None:
                dets.append(d)
        return dets


def build(cfg, s):
    m = (s or {}).get("model") or cfg["model"]
    return UNetPhoto(cfg, max_det=m["max_det"], band=m["boundary_px"], min_px=m["min_instance_px"])


SPEC = Spec(Path(__file__).resolve().parent, arch="r50", title="U-Net, ResNet-50 encoder (ImageNet weights), 4 classes + connected components", build=build)
