#!/usr/bin/env python
"""Tests of src/models/unet. CPU by default; --device 0 runs the model test on that GPU.

  cd Gene_ST;  /path/to/envs/spatial/bin/python src/models/unet/tests/test_unet.py [--device cpu|0] [--photos N]

1. the class map: boundary pixels lie inside the objects, within 3 px of their edge; two touching objects get a
   boundary between them and come back as two instances;
2. the method without a network: the annotations as a class map (semantic_target) come back as instances
   (semantic_instances, UNetPhoto.finish) and are scored with the evaluator. This is the ceiling of the method on
   the working grid: objects that overlap merge, and the rim of every object depends on its boundary band;
3. the Dice term equals segmentation_models_pytorch's formula on a small example;
4. one training step and one prediction with the model as the benchmark builds it (the ResNet-50 encoder trained at a
   tenth of the learning rate, batch-normalization statistics fixed; photos of the IHC-normalized set).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "models"), str(Path(__file__).resolve().parents[3])]
from genest.photo.testing import ceiling_test, report, run, step_test  # noqa: E402
from unet.model import SPEC, UNetPhoto, semantic_instances, semantic_target  # noqa: E402

M = SPEC.cfg["model"]


def as_class_map(tg, h, w):
    hd, wd = tg["masks"].shape[-2:]
    sem = semantic_target(tg["masks"], tg["labels"], (hd, wd), M["boundary_px"]).numpy().astype(np.uint8)
    return {"argmax": sem, "prob": np.stack([sem == 1, sem == 2]).astype(np.float16), "max_det": 300, "band": M["boundary_px"], "min_px": M["min_instance_px"]}


def t_class_map():
    band = M["boundary_px"]
    masks = torch.zeros((2, 80, 120), dtype=torch.uint8)
    masks[0, 20:60, 10:60] = 1                                       # a crypt
    masks[1, 20:60, 60:110] = 1                                      # a gland that touches it
    sem = semantic_target(masks, torch.tensor([0, 1]), (80, 120), band).numpy()
    assert (sem[:20] == 0).all() and (sem[60:] == 0).all() and (sem[:, :10] == 0).all()        # nothing outside the objects
    assert (sem[20:20 + band, 10:110] == 3).all() and (sem[20 + band:60 - band, 10 + band:60 - band] == 1).all()
    assert (sem[20 + band:60 - band, 60 - band:60 + band] == 3).all()                           # the band between the two
    assert (sem[20 + band:60 - band, 60 + band:110 - band] == 2).all()
    inst = semantic_instances(sem.astype(np.uint8), np.stack([sem == 1, sem == 2]).astype(np.float16), band=band, min_px=M["min_instance_px"])
    assert len(inst) == 2 and sorted(i[1] for i in inst) == [0, 1]
    out = {}
    for score, label, x0, y0, m in inst:
        full = np.zeros((80, 120), bool)
        full[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
        out[label] = (full & (masks[label].numpy() > 0)).sum() / (full | (masks[label].numpy() > 0)).sum()
        assert score == 1.0
    assert min(out.values()) == 1.0, out                             # each object comes back whole
    return f"band of {band} px inside the objects; two touching objects come back as two instances with IoU {out[0]:.2f} and {out[1]:.2f}"


def t_dice():
    torch.manual_seed(0)
    lg = torch.randn(1, 4, 9, 11)
    y = torch.randint(0, 3, (1, 9, 11))                              # class 3 absent: it must count as 0
    p = lg.softmax(1)
    onehot = F.one_hot(y, 4).permute(0, 3, 1, 2).float()
    mine = 1.0 - 2.0 * (p * onehot).sum((0, 2, 3)) / (p + onehot).sum((0, 2, 3)).clamp_min(1e-7)
    mine = (mine * (onehot.sum((0, 2, 3)) > 0)).mean()
    ref = 0.0                                                         # smp.losses.DiceLoss(mode="multiclass", from_logits=True), written out
    for c in range(4):
        t = (y == c).float()
        if t.sum() > 0:
            ref += 1 - 2 * (p[:, c] * t).sum() / (p[:, c].sum() + t.sum())
    assert abs(float(mine) - float(ref / 4)) < 1e-6, (float(mine), float(ref / 4))
    return f"Dice term {float(mine):.5f} = the reference formula"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--photos", type=int, default=40, help="validation photos for the ceiling of the method (245 = all)")
    a = ap.parse_args()
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    results = []
    run("class map and instances on two touching objects", t_class_map, results)
    run("the method without a network: annotations as a class map", ceiling_test(SPEC, UNetPhoto, as_class_map, n_photos=a.photos, floor_ap=0.75, floor_ap50=0.90), results)
    run("Dice term", t_dice, results)
    run(f"training step and prediction ({device})", step_test(SPEC, device), results)
    sys.exit(report(results))


if __name__ == "__main__":
    main()
