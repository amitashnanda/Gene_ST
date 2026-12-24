#!/usr/bin/env python
"""Unit tests for yolo.data (env bench_yolo26; plain asserts).
Usage:  PYTHONNOUSERSITE=1 python -m yolo.tests.test_data  (from src/)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics.utils.instance import Instances

sys.path[:0] = [str(Path(__file__).resolve().parents[3] / "models"), str(Path(__file__).resolve().parents[3])]
from yolo.data import GLASS, GenestTrainTransform, GroupedBatchSampler, rot90_instances, scaled_size  # noqa: E402


def _shapes(n=37, seed=0):
    rng = np.random.default_rng(seed)
    return [(int(rng.integers(200, 1500)), int(rng.integers(200, 1500))) for _ in range(n)]


def test_sampler_train_ranks_and_canvas():
    shapes = _shapes()
    seen = []
    lens = []
    for rank in (0, 1):
        s = GroupedBatchSampler(shapes, 2, True, rank=rank, world=2, seed=3)
        s.set_epoch(5)
        bl = list(s)
        lens.append(len(bl))
        assert len(bl) == len(s)
        for batch in bl:
            H, W = batch[0][1]["H"], batch[0][1]["W"]
            assert H % 32 == 0 and W % 32 == 0
            for i, p in batch:
                h, w = scaled_size(*shapes[i], p["s"])
                if p["k"] % 2:
                    h, w = w, h
                assert h <= H and w <= W and (p["H"], p["W"]) == (H, W)
            seen += [i for i, _ in batch]
    assert lens[0] == lens[1], lens                                    # DDP: same number of batches per rank
    assert set(seen) == set(range(len(shapes)))                        # every image every epoch
    a = [b for b in GroupedBatchSampler(shapes, 2, True, seed=3)]
    s2 = GroupedBatchSampler(shapes, 2, True, seed=3)
    s2.set_epoch(1)
    assert [x[0] for x in a] != [x[0] for x in s2]                     # batches change with the epoch


def test_sampler_val_no_repeats_no_rotation():
    shapes = _shapes()
    seen = []
    for rank in (0, 1):
        for batch in GroupedBatchSampler(shapes, 3, False, rank=rank, world=2):
            for i, p in batch:
                assert p["k"] == 0 and p["s"] == 1.0
                h, w = shapes[i]
                assert h <= p["H"] and w <= p["W"]
            seen += [i for i, _ in batch]
    assert sorted(seen) == list(range(len(shapes)))                    # each image exactly once


def _labels(h=300, w=500):
    img = np.full((h, w, 3), 200, np.uint8)
    poly = np.array([[60, 40], [300, 70], [420, 250], [120, 260]], np.float32)   # x, y in px
    cv2.fillPoly(img, [poly.astype(np.int32)], (0, 0, 255))
    seg = poly.copy()
    seg[:, 0] /= w
    seg[:, 1] /= h
    x0, y0 = seg.min(0)
    x1, y1 = seg.max(0)
    inst = Instances(np.array([[(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]], np.float32), seg[None],
                     bbox_format="xywh", normalized=True)
    return {"img": img, "instances": inst, "cls": np.zeros((1, 1), np.float32)}


def test_transform_labels_follow_image():
    for k in (0, 1, 2, 3):
        for s in (0.8, 1.0, 1.2):
            for seed in range(4):
                lab = _labels()
                h, w = scaled_size(300, 500, s)
                if k % 2:
                    h, w = w, h
                H, W = (h + 31) // 32 * 32 + 64, (w + 31) // 32 * 32 + 32
                lab["genest"] = {"H": H, "W": W, "k": k, "s": s, "seed": seed}
                out = GenestTrainTransform({"flip_p": 0.5, "brightness": 0.0, "contrast": 0.0})(lab)
                img, inst = out["img"], out["instances"]
                assert img.shape[:2] == (H, W)
                red = (img[..., 2] > 150) & (img[..., 0] < 80)
                m = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m, [np.round(inst.segments[0] * 16).astype(np.int32)], 1, shift=4)
                iou = (red & (m > 0)).sum() / (red | (m > 0)).sum()
                assert iou > 0.97, (k, s, seed, iou)
                bb = inst.bboxes[0]
                sx, sy = inst.segments[0][:, 0], inst.segments[0][:, 1]
                assert np.allclose(bb, [sx.min(), sy.min(), sx.max(), sy.max()], atol=1.0)
                assert (img[~((img != GLASS).any(-1))] == GLASS).all()


def test_rot90_instances_matches_numpy():
    lab = _labels()
    inst = lab["instances"]
    inst.convert_bbox("xyxy")
    inst.denormalize(500, 300)
    img = np.rot90(lab["img"], 1)
    w, h = rot90_instances(inst, 1, 500, 300)
    assert (h, w) == img.shape[:2]
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(inst.segments[0] * 16).astype(np.int32)], 1, shift=4)
    red = (img[..., 2] > 150) & (img[..., 0] < 80)
    assert (red & (m > 0)).sum() / (red | (m > 0)).sum() > 0.97


def test_sampler_solo_large_images():
    """Images above solo_px get batches of their own; the batch count is fixed; every image is seen each epoch."""
    rng = np.random.default_rng(5)
    shapes = np.stack([rng.integers(300, 4000, 101), rng.integers(300, 4000, 101)], 1)
    solo_px = 6e6
    big = set(np.flatnonzero(shapes[:, 0] * shapes[:, 1] > solo_px).tolist())
    assert 0 < len(big) < 101
    for train, world in ((True, 3), (False, 3), (True, 1)):
        samplers = [GroupedBatchSampler(shapes, 2, train, rank=r, world=world, seed=0, solo_px=solo_px)
                    for r in range(world)]
        totals = set()
        for epoch in (0, 1):
            seen = []
            for s in samplers:
                s.set_epoch(epoch)
                batches = list(s)
                assert len(batches) == len(s)
                for bt in batches:
                    ids = [i for i, _ in bt]
                    assert len(ids) <= 2 and (len(ids) == 1 or not (set(ids) & big)), ids
                    seen += ids
            totals.add(sum(len(s) for s in samplers))
            assert set(seen) == set(range(101)), (train, world)
            if not train:
                assert len(seen) == 101                      # validation: no repeats
        assert len(totals) == 1                               # same batch count every epoch
        if train:
            assert len({len(s) for s in samplers}) == 1        # equal batches per rank (multi-GPU lockstep)



def test_adaptive_sampler_budget_and_coverage():
    """Option 2: fixed batch count, equal per rank, every image each epoch, budget held, contents change per epoch."""
    from yolo.data import AdaptiveBatchSampler
    rng = np.random.default_rng(9)
    shapes = np.stack([rng.integers(300, 4000, 151), rng.integers(300, 4000, 151)], 1)
    budget, cap = 16e6, 8
    for world in (1, 2, 3):
        samplers = [AdaptiveBatchSampler(shapes, True, rank=r, world=world, seed=0, stride=256, px_per_step=budget,
                                         max_per_step=cap) for r in range(world)]
        assert len({len(s) for s in samplers}) == 1
        contents = []
        for epoch in (0, 1, 2):
            seen, comp = [], set()
            for s in samplers:
                s.set_epoch(epoch)
                bl = list(s)
                assert len(bl) == len(s)
                for bt in bl:
                    ids = [i for i, _ in bt]
                    H, W = bt[0][1]["H"], bt[0][1]["W"]
                    assert len(ids) <= cap and (len(ids) == 1 or len(ids) * H * W <= budget * 1.0001), (len(ids), H, W)
                    for i, p in bt:                       # every image fits its canvas after scale and turns
                        hh, ww = scaled_size(*shapes[i], p["s"])
                        if p["k"] % 2:
                            hh, ww = ww, hh
                        assert hh <= H and ww <= W
                    seen += ids
                    comp.add(tuple(sorted(ids)))
            assert set(seen) == set(range(len(shapes)))
            contents.append(comp)
        assert contents[0] != contents[1] or contents[1] != contents[2]



def test_stain_aug_changes_colour_only():
    """P4: with the same batch parameters, the stain-augmented transform gives the same geometry as P1's."""
    cfg = {"flip_p": 0.5, "brightness": 0.1, "contrast": 0.1}
    sa = {"p_hed": 1.0, "p_dab_swap": 1.0, "p_grey": 0.0, "p_blur": 0.0, "p_jpeg": 0.0}
    for k in (0, 1):
        for seed in range(4):
            a, b = _labels(), _labels()
            h, w = (300, 500) if k % 2 == 0 else (500, 300)
            for lab in (a, b):
                lab["genest"] = {"H": h + 64, "W": w + 64, "k": k, "s": 1.0, "seed": seed}
                lab["im_file"] = "/x/images/train/RUQ_0001.png"
            oa = GenestTrainTransform(cfg)(a)
            ob = GenestTrainTransform({**cfg, "stain_aug": sa}, stain_of={"RUQ_0001": "IHC"})(b)
            assert oa["img"].shape == ob["img"].shape
            assert np.allclose(oa["instances"].segments, ob["instances"].segments)
            assert np.allclose(oa["instances"].bboxes, ob["instances"].bboxes)
            assert np.abs(oa["img"].astype(int) - ob["img"]).mean() > 1      # the colours did change



def test_sampler_changes_every_epoch_without_set_epoch():
    """1-GPU Ultralytics never calls set_epoch: each pass must still be a new epoch; set_epoch(e) stays exact."""
    shapes = _shapes(60, seed=4)
    s = GroupedBatchSampler(shapes, 2, True, world=1, seed=0)
    p1, p2 = list(s), list(s)
    assert p1 != p2 and s.epoch == 1                         # second pass = epoch 1
    s.set_epoch(0)
    assert list(s) == p1                                     # explicit epoch reproduces epoch 0
    s.set_epoch(1)
    assert list(s) == p2
    v = GroupedBatchSampler(shapes, 2, False, world=1)       # validation never changes
    assert list(v) == list(v)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"all {len(tests)} tests passed")
