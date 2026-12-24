#!/usr/bin/env python
"""Tests of src/models/mask2former. CPU by default; --device 0 runs the model test on that GPU.

  cd Gene_ST;  /path/to/envs/spatial/bin/python src/models/mask2former/tests/test_mask2former.py [--device cpu|0]

1. the mask path without a network: the annotations as logit maps at stride 4 of the working image (what the model
   predicts) come back in place through Mask2FormerPhoto.finish; their score is the ceiling of this mask format;
2. the model as the benchmark builds it: 200 object queries (the 100 pretrained ones kept), two classes, the Swin
   backbone separate from the decoders;
3. one training step and one prediction (the Swin backbone trained at a tenth of the learning rate; photos of the
   IHC-normalized set).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "models"), str(Path(__file__).resolve().parents[3])]
from genest.photo.testing import ceiling_test, report, run, step_test  # noqa: E402
from mask2former.model import SPEC, Mask2FormerPhoto  # noqa: E402


def as_logit_maps(tg, h, w):
    m = tg["masks"].numpy().astype(np.float32)
    n, hd, wd = m.shape
    hp, wp = hd + (-hd) % 32, wd + (-wd) % 32                           # the working image is padded to a multiple of 32
    pad = np.zeros((n, hp, wp), np.float32)
    pad[:, :hd, :wd] = m
    cov = pad.reshape(n, hp // 4, 4, wp // 4, 4).mean((2, 4))
    return {"scores": np.ones(n, np.float32), "labels": tg["labels"].numpy(), "logits": (cov - 0.5) * 8}


def t_build(device):
    def go():
        model = SPEC.build(SPEC.cfg, None).to(device)
        tm = model.m2f.model.transformer_module
        q = SPEC.cfg["model"]["queries"]
        assert tm.queries_embedder.weight.shape[0] == q == tm.queries_features.weight.shape[0] == model.m2f.config.num_queries
        assert model.m2f.config.num_labels == 2
        names = [n for n, _ in model.named_parameters()]
        bb = [n for n in names if n.startswith("backbone.")]
        assert bb and not any("pixel_level_module.encoder" in n for n in names if n.startswith("m2f."))   # the backbone exists once
        return f"{q} object queries, 2 classes; {len(bb)} backbone tensors, {len(names) - len(bb)} decoder tensors"
    return go


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    results = []
    run("mask path: annotations as logit maps of 4 µm cells", ceiling_test(SPEC, Mask2FormerPhoto, as_logit_maps, floor_ap=0.90, floor_ap50=0.99), results)
    run("the model as built", t_build(device), results)
    run(f"training step and prediction ({device})", step_test(SPEC, device), results)
    sys.exit(report(results))


if __name__ == "__main__":
    main()
