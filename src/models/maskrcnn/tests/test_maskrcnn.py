#!/usr/bin/env python
"""Tests of src/models/maskrcnn. CPU by default; --device 0 runs the model tests on that GPU.

  cd Gene_ST;  /path/to/envs/spatial/bin/python src/models/maskrcnn/tests/test_maskrcnn.py [--device cpu|0]

1. the mask path without a network: the annotations as boxes with 28 x 28 masks (what the mask head predicts) come back
   in place through MaskRCNNPhoto.finish; their score is the ceiling of this mask format;
2. the detector does not resize the photo, in training or at inference;
3. one training step and one prediction with the model as the benchmark builds it (the whole ResNet trained, at a
   tenth of the learning rate; photos of the IHC-normalized set).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "models"), str(Path(__file__).resolve().parents[3])]
from genest.photo.testing import ceiling_test, report, run, step_test  # noqa: E402
from maskrcnn.model import SPEC, MaskRCNNPhoto  # noqa: E402


def as_box_masks(tg, h, w, size=28):
    m = tg["masks"].numpy()
    boxes = tg["boxes"].numpy()
    probs = np.zeros((len(m), size, size), np.float32)
    for j, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
        probs[j] = cv2.resize(m[j, y1:y2, x1:x2].astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    return {"scores": np.ones(len(m), np.float32), "labels": tg["labels"].numpy(), "boxes": boxes, "probs": probs}


def t_no_resize(device):
    def go():
        model = SPEC.build(SPEC.cfg, None).to(device)
        x = torch.rand(3, 96, 160, device=device)
        out = []
        for mode in (True, False):
            model.train(mode)
            il, _ = model.rcnn.transform([x])
            assert tuple(il.tensors.shape[-2:]) == (96, 160) and il.image_sizes == [(96, 160)], il.image_sizes
            out.append(tuple(il.tensors.shape[-2:]))
        n_bn = sum(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())
        model.train()
        assert n_bn > 0 and not any(m.training for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d))
        return f"a 96 x 160 image stays 96 x 160 in training and at inference; {n_bn} batch-normalization layers keep their statistics in training"
    return go


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    results = []
    run("mask path: annotations as boxes with 28 x 28 masks", ceiling_test(SPEC, MaskRCNNPhoto, as_box_masks, floor_ap=0.60, floor_ap50=0.97), results)
    run("no resizing inside the detector", t_no_resize(device), results)
    run(f"training step and prediction ({device})", step_test(SPEC, device), results)
    sys.exit(report(results))


if __name__ == "__main__":
    main()
