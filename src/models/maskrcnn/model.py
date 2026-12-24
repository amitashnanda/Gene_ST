"""Mask R-CNN ResNet-50-FPN v2 (torchvision, COCO weights) on whole photos: the model of src/models/maskrcnn.

The working image is the whole photo at 1.0 µm/px (genest.photo.model.PhotoModel). The detector neither resizes nor
crops it: torchvision's own transform is replaced by one that only normalizes the colours. The two class layers are
new (Crypt, Gland); everything else starts from the COCO weights. Batch-normalization layers keep their COCO
statistics (one photo per step). The whole ResNet is trained (config.yaml, model.trainable_backbone_layers = 5), at
lr x backbone_mult. Float32 throughout: anchors and boxes are pixel coordinates.

Prediction: boxes in working pixels and a 28 x 28 mask inside each box; `finish` pastes each mask into the 0.5 µm/px
frame of the photo in one resampling step (cell (i, j) of the M x M mask covers 1 / M of its box in each direction).
"""
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

from genest.photo.common import sha256
from genest.photo.model import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES, PhotoModel, tight
from genest.photo.train import Spec


class PlainTransform(nn.Module):
    """Takes the place of torchvision's GeneralizedRCNNTransform: input normalization and NO resizing, in training and
    at inference. (torchvision's own `_skip_resize` only holds in training mode; at inference it would shrink every
    photo to `min_size`.)"""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def forward(self, images, targets=None):
        from torchvision.models.detection.image_list import ImageList
        x = (torch.stack(list(images)) - self.mean) / self.std
        return ImageList(x, [(int(i.shape[-2]), int(i.shape[-1])) for i in images]), targets

    def postprocess(self, result, image_shapes, original_image_sizes):
        """Nothing is rescaled; the masks stay as the head made them (M x M per box) and are pasted by
        MaskRCNNPhoto.finish directly into the 0.5 µm/px frame."""
        for size, orig in zip(image_shapes, original_image_sizes):
            if tuple(size) != tuple(orig):
                raise RuntimeError(f"the image size changed inside the detector: {tuple(orig)} -> {tuple(size)}")
        return result


class MaskRCNNPhoto(PhotoModel):
    backbone_prefixes = ("rcnn.backbone.body.",)                        # the ResNet: lr x backbone_mult

    def __init__(self, cfg, max_det=300, trainable_layers=5, box_nms=0.7):
        super().__init__(max_det)
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
        w = cfg["weights"]
        f = Path(w["file"])
        if not f.is_file() or sha256(f) != w["sha256"]:
            raise FileNotFoundError(f"{f}: COCO weights of Mask R-CNN are missing or differ from the recorded sha256")
        os.environ["TORCH_HOME"] = str(f.parents[2])                     # .../torch/hub/checkpoints/<file>: use the cached file
        m = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_detections_per_img=max_det, box_score_thresh=0.001,
                                     box_nms_thresh=box_nms, trainable_backbone_layers=trainable_layers)
        m.transform = PlainTransform(IMAGENET_MEAN, IMAGENET_STD)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, NUM_CLASSES + 1)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, NUM_CLASSES + 1)
        self.rcnn = m

    def train(self, mode=True):
        super().train(mode)
        for mod in self.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()                                               # COCO statistics stay (one photo per step)
        return self

    def loss(self, dimg, target):
        t = {"boxes": target["boxes"], "labels": target["labels"] + 1, "masks": target["masks"]}
        ld = self.rcnn([dimg[0]], [t])
        return sum(ld.values()), {k.replace("loss_", ""): float(v) for k, v in ld.items()}

    def raw(self, dimg, size, min_score, max_det):
        self.rcnn.roi_heads.detections_per_img, self.rcnn.roi_heads.score_thresh = max_det, min_score
        out = self.rcnn([dimg[0]])[0]                     # boxes in working pixels; masks N x 1 x M x M probabilities inside the box
        return {"scores": out["scores"].float().cpu().numpy(), "labels": (out["labels"] - 1).cpu().numpy(),
                "boxes": out["boxes"].float().cpu().numpy(), "probs": out["masks"][:, 0].float().cpu().numpy()}

    @staticmethod
    def finish(raw, min_score=0.001):
        h, w = raw["size"]
        dets = []
        for j in range(len(raw["scores"])):
            score = float(raw["scores"][j])
            if score < min_score:
                continue
            x1, y1, x2, y2 = (float(v) * 2.0 for v in raw["boxes"][j])                  # working pixels -> photo pixels
            x0, y0 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
            xe, ye = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
            if xe <= x0 or ye <= y0 or x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
                continue
            p = raw["probs"][j]
            sx, sy = p.shape[1] / (x2 - x1), p.shape[0] / (y2 - y1)                     # mask cells per photo pixel
            A = np.float64([[sx, 0, (x0 + 0.5 - x1) * sx - 0.5], [0, sy, (y0 + 0.5 - y1) * sy - 0.5]])   # output pixel -> mask index
            up = cv2.warpAffine(p, A, (xe - x0, ye - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > 0.5
            d = tight(score, raw["labels"][j], up, x0, y0, h, w)
            if d is not None:
                dets.append(d)
        return dets


def build(cfg, s):
    m = (s or {}).get("model") or cfg["model"]
    return MaskRCNNPhoto(cfg, max_det=m["max_det"], trainable_layers=m["trainable_backbone_layers"], box_nms=m["box_nms"])


SPEC = Spec(Path(__file__).resolve().parent, arch="r50fpn", title="Mask R-CNN ResNet-50-FPN v2 (torchvision, COCO weights)", build=build)
