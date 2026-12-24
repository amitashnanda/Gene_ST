#!/usr/bin/env python
"""yolo.patches gives the same overlaps as the original Ultralytics 8.4.215 code (CPU, and GPU when available),
and on GPU measures peak memory on a case the size of the P1 out-of-memory step.

Run: python src/models/yolo/tests/test_patches.py [--big]   (--big: GPU memory comparison, ~20 s)
"""
import os
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "models"), str(Path(__file__).resolve().parents[3])]
os.environ.setdefault("YOLO_CONFIG_DIR", "/path/to/cache/ultralytics")
os.environ.setdefault("YOLO_AUTOINSTALL", "False")

import yolo.patches as P  # noqa: E402
from ultralytics.utils import tal  # noqa: E402


def case(bs, n_max, na, nm, mh, mw, device, seed=0):
    """Random but valid assigner inputs: all (image, gt, anchor) pairs; boxes in input pixels (proto = 1/4)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    def rand(*s):
        return torch.rand(*s, generator=gen)
    W, H = mw * 4, mh * 4
    def boxes(*lead):
        xy = rand(*lead, 2) * torch.tensor([W * 0.8, H * 0.8])
        wh = 8 + rand(*lead, 2) * torch.tensor([W * 0.3, H * 0.3])
        return torch.cat([xy, xy + wh], -1)
    gt_b, pd_b = boxes(bs, n_max), boxes(bs, na)
    gt_masks = torch.zeros(bs, n_max, mh, mw, dtype=torch.bool)
    for bi in range(bs):
        for gi in range(n_max):
            x1, y1, x2, y2 = (gt_b[bi, gi] / 4).long().tolist()
            gt_masks[bi, gi, y1:y2, x1:x2] = True
    b, g, a = torch.meshgrid(torch.arange(bs), torch.arange(n_max), torch.arange(na), indexing="ij")
    t = {"indices": (b.reshape(-1), g.reshape(-1), a.reshape(-1)), "gt_bboxes": gt_b, "pd_bboxes": pd_b,
         "scores": rand(bs, na, 2), "labels": (rand(bs, n_max, 1) > 0.5).long(),
         "pd_coef": torch.randn(bs, na, nm, generator=gen), "mask_scale": torch.full((bs, 1), 0.25),
         "proto": torch.randn(bs, nm, mh, mw, generator=gen), "gt_masks": gt_masks}
    t = {k: (tuple(x.to(device) for x in v) if isinstance(v, tuple) else v.to(device)) for k, v in t.items()}
    asg = tal.SegTaskAlignedAssigner(topk=10, num_classes=2, alpha=0.5, beta=6.0)
    asg.bs, asg.n_max_boxes = bs, n_max
    return asg, t


def run(fn, asg, t):
    return fn(asg, t["indices"], t["gt_bboxes"], t["pd_bboxes"], t["scores"], t["labels"], t["pd_coef"],
              t["mask_scale"], t["proto"], t["gt_masks"])


def test_same_as_original_cpu():
    for bs, n_max, na in ((1, 4, 60), (2, 7, 300), (3, 12, 500)):
        asg, t = case(bs, n_max, na, 32, 48, 64, "cpu", seed=bs)
        ref, new = run(P.ORIGINAL, asg, t), run(P.pair_overlaps, asg, t)
        assert torch.equal(ref, new), (bs, (ref - new).abs().max())
        assert (new > 0).any()


def test_same_as_original_gpu():
    if not torch.cuda.is_available():
        return "SKIP (no GPU)"
    asg, t = case(2, 20, 2000, 32, 96, 128, "cuda", seed=7)
    ref, new = run(P.ORIGINAL, asg, t), run(P.pair_overlaps, asg, t)
    assert torch.allclose(ref, new, atol=1e-6, rtol=0), (ref - new).abs().max()


def big_memory():
    """One image, 170 objects, prototype 1240 x 928 (a P1 worst-case canvas at scale 1.2): peak GPU memory."""
    out = {}
    for name, fn in (("patched", P.pair_overlaps), ("original", P.ORIGINAL)):
        asg, t = case(1, 170, 6000, 32, 928, 1240, "cuda", seed=3)
        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            res = run(fn, asg, t); torch.cuda.synchronize()
            out[name] = (round((torch.cuda.max_memory_allocated() - base) / 2**30, 2), res)
        except torch.OutOfMemoryError:
            out[name] = ("OOM", None)
        del asg, t
    if out["original"][1] is not None:
        assert torch.allclose(out["original"][1], out["patched"][1], atol=1e-6, rtol=0)
    return {k: v[0] for k, v in out.items()}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            r = fn()
            print(f"{r.split()[0] if r else 'PASS'} {name} {r[5:] if r else ''}".rstrip())
    if "--big" in sys.argv and torch.cuda.is_available():
        print("peak extra GPU memory in pair_overlaps (GB):", big_memory())
