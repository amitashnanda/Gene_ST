#!/usr/bin/env python
"""Tests of the instance model pieces (src/models/fm/core/model.py, data.py).

  /path/to/envs/spatial/bin/python src/models/fm/tests/test_model.py [--device 0|cpu] [--skip-gpu]

1. resample_tokens places tokens by position (identity at equal strides; a marked token lands where it belongs);
2. augment(): the outlines follow the image through zoom, flips and the quarter turn;
3. instance_targets(): masks on the decoder grid equal the outlines rasterized at 0.5 µm/px and halved;
4. cell_labels(): edge cells follow the outlines;
5. (GPU) both heads on one real photo with a small encoder: finite losses, gradients reach the adapter and the head
   but not the encoder, predictions lie inside the photo frame; the same for the controls without a foundation model;
7. the token path: with a stand-in encoder (token = mean colour of its patch), the tokens placed on the pyramid cells
   equal the decoder image under those cells, for both encoder scales, with random tile offsets and with overlap;
6. the mask path: annotations in the form each head predicts (Mask2Former logit cells, Mask R-CNN box masks) come back
   in place through InstanceModel.finish (IoU and centroid against the evaluation's raster of the outline).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
from common import hf_env, load_config  # noqa: E402
from data import TrainPhotos, augment, cell_labels, instance_targets  # noqa: E402
from model import InstanceModel, resample_tokens  # noqa: E402

CFG = load_config()
hf_env(CFG)


def run(name, fn, results):
    try:
        info = fn()
        results.append((name, True, info or ""))
    except Exception as e:  # noqa: BLE001
        import traceback
        results.append((name, False, traceback.format_exc().strip().split("\n")[-1][:220]))


def t_resample():
    tok = torch.rand(1, 5, 9, 13)
    same = resample_tokens(tok, 7, 7, (9, 13))
    assert torch.allclose(same, tok, atol=1e-5)
    z = torch.zeros(1, 1, 20, 30)
    z[0, 0, 12, 21] = 1.0                                         # token covering pixels y 84..91, x 147..154 (stride 7)
    for stride in (4, 8, 16, 32):
        size = (-(-140 // stride), -(-210 // stride))
        out = resample_tokens(z, 7, stride, size)[0, 0]
        yy, xx = np.unravel_index(int(out.argmax()), out.shape)
        cy, cx = (yy + 0.5) * stride, (xx + 0.5) * stride          # centre of the strongest cell, in pixels
        assert abs(cy - 87.5) <= stride and abs(cx - 150.5) <= stride, (stride, cy, cx)
    return "identity exact; marked token found at its position for strides 4-32"


def t_token_alignment():
    """End to end geometry of the tokens: photo -> encoder grid -> tiles (random offset / overlap) -> stitched map ->
    pyramid cells. With a stand-in encoder whose token is the mean colour of its patch, the token placed on a pyramid
    cell must equal the mean colour of the decoder image under that cell; a shift by one cell must be clearly worse."""
    import torch.nn as nn
    from stitch import Stitcher

    class MeanEncoder(nn.Module):
        patch = 14

        def forward(self, x):
            return [F.avg_pool2d(x, 14)]

    g = torch.Generator().manual_seed(0)
    noise = torch.rand(1, 3, 16, 22, generator=g)                             # structures of about 75 px: several tokens wide
    img = F.interpolate(noise, size=(1213, 1657), mode="bicubic", align_corners=False).clamp(0, 1)[0]   # smooth, odd size
    out = []
    for um, dec in ((0.5, 1.0), (1.0, 1.0), (0.5, 0.5)):                       # encoder pixel size, decoder grid (µm/px)
        m = InstanceModel.__new__(InstanceModel)
        nn.Module.__init__(m)
        m.um_enc, m.um_dec, m.template, m.overlap_eval, m.control, m.grad_chunk = um, dec, None, 0.5, None, None
        m.stitch = Stitcher(MeanEncoder(), tile=448, amp=False)
        eimg, dimg, (hd, wd) = m.grids(img)
        for training in (True, False):
            tok = m.encode(eimg, training, generator=g)[0]
            for stride in (4, 8, 16, 32):
                size = (dimg.shape[-2] // stride, dimg.shape[-1] // stride)
                got = resample_tokens(tok, 14 * um / dec, stride, size)[0]            # token stride in decoder pixels
                want = F.avg_pool2d(dimg, stride)[0]
                hh, ww = hd // stride - 1, wd // stride - 1                     # cells that lie fully inside the photo
                err = lambda a, b: float((a[:, 1:hh, 1:ww] - b[:, 1:hh, 1:ww]).abs().mean())  # noqa: E731
                e0 = err(got, want)
                e = {(s, d): err(torch.roll(got, s, dims=d), want) for s in (1, -1) for d in (1, 2)}
                # aligned must be clearly best, and a shift up / left must cost the same as down / right: an offset of a
                # fraction of a cell would make one direction cheaper than the other
                asym = max(abs(e[(1, d)] - e[(-1, d)]) / (e[(1, d)] + e[(-1, d)]) for d in (1, 2))
                assert e0 < 0.6 * min(e.values()) and asym < 0.05, (um, dec, training, stride, e0, e, asym)
                out.append((e0 / min(e.values()), asym))
    return (f"encoder at 0.5 and 1.0 µm/px, decoder grid at 1.0 and 0.5 µm/px, strides 4-32, training and inference tiling: aligned error at most {max(o[0] for o in out):.2f} of the "
            f"error after a one-cell shift; asymmetry between opposite shifts at most {max(o[1] for o in out):.3f}")


def t_epoch_groups():
    """Size-grouped steps: every photo of the epoch appears once (plus at most 3 repeats), groups are complete, and the
    photos of a group are of similar size; the GPUs' shares of a step are disjoint."""
    ds = TrainPhotos(CFG, seed=0)
    groups = ds.epoch_groups(3, group=4, chunk=64)
    flat = [i for g in groups for i in g]
    assert all(len(g) == 4 for g in groups) and len(groups) == -(-len(ds) // 4)
    assert set(flat) == set(ds.epoch_indices(3)) and len(flat) - len(set(flat)) <= 3
    assert groups == ds.epoch_groups(3, group=4, chunk=64) and groups != ds.epoch_groups(4, group=4, chunk=64)
    area = lambda i: ds.base.meta(ds.order[i % 1_000_000])["height"] * ds.base.meta(ds.order[i % 1_000_000])["width"]  # noqa: E731
    ratio = np.array([max(map(area, g)) / np.mean(list(map(area, g))) for g in groups])
    allr = np.array([area(i) for i in flat])
    rng = np.random.default_rng(0)
    rand = np.array([allr[rng.choice(len(allr), 4, replace=False)].max() / allr[rng.choice(len(allr), 4, replace=False)].mean() for _ in range(2000)])
    assert ratio.mean() < 1.25, ratio.mean()
    return (f"{len(groups)} steps of 4 photos; largest photo of a step is on average {ratio.mean():.2f} x the step's mean "
            f"(random groups: about {np.mean([allr[rng.choice(len(allr), 4, replace=False)].max() for _ in range(2000)]) / allr.mean():.2f} x the overall mean)")


def t_resample_mixed_precision(device):
    """Under bfloat16 autocast the tokens of a large photo must land where they land in float32."""
    def go():
        g = torch.Generator().manual_seed(0)
        tok = torch.rand(1, 8, 290, 350, generator=g).to(device)                 # a 4,060 x 4,900 px photo at patch 14
        worst = 0.0
        for stride in (4, 8, 16, 32):
            size = (-(-290 * 7 // stride), -(-350 * 7 // stride))
            ref = resample_tokens(tok, 7, stride, size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                got = resample_tokens(tok.to(torch.bfloat16), 7, stride, size)
            worst = max(worst, float((got.float() - ref).abs().max()))
        assert worst < 0.02, worst                                               # only the bfloat16 rounding of the token values
        return f"largest difference to float32 on a 290 x 350 token map: {worst:.4f} (token values in [0, 1])"
    return go


def raster(p, h, w):
    """Outline -> mask with the evaluation's rasterizer (pycocotools)."""
    from pycocotools import mask as mu
    q = np.clip(np.asarray(p, np.float64), [0, 0], [w, h])
    return mu.decode(mu.frPyObjects([q.reshape(-1).tolist()], h, w))[..., 0] > 0


def synthetic(seed=0, h=1210, w=1630, n=6):
    """A photo whose pixels are 255 inside n blobs of crypt size (ellipse outlines as polygons) and 0 outside.
    Sizes as in the data at 0.5 µm/px: half axes 150-400 px and 70-110 px."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    polys = []
    for k in range(n):
        cx, cy = rng.uniform(300, w - 300), rng.uniform(300, h - 300)
        a, b, th = rng.uniform(150, 400), rng.uniform(70, 110), rng.uniform(0, np.pi)
        t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        x = cx + a * np.cos(t) * np.cos(th) - b * np.sin(t) * np.sin(th)
        y = cy + a * np.cos(t) * np.sin(th) + b * np.sin(t) * np.cos(th)
        p = np.stack([x, y], 1).astype(np.float32)
        polys.append((1 + k % 2, p))
        img[raster(p, h, w)] = 255
    return img, polys


def t_augment():
    worst, shift = 1.0, 0.0
    for seed in range(12):
        img, polys = synthetic(seed)
        a_img, a_polys = augment(img, polys, np.random.default_rng(seed), zoom=(0.8, 1.2), jitter=0)
        h, w = a_img.shape[:2]
        want = a_img[..., 0] > 127                                    # where the blobs are after the augmentation
        got = np.zeros((h, w), bool)
        for _, p in a_polys:
            got |= raster(p, h, w)
        iou = (want & got).sum() / max(1, (want | got).sum())
        worst = min(worst, iou)
        yw, xw = np.nonzero(want)
        yg, xg = np.nonzero(got)
        shift = max(shift, abs(yw.mean() - yg.mean()), abs(xw.mean() - xg.mean()))   # a 1 px slip in a flip or turn shows here
    assert worst > 0.985 and shift < 0.3, (worst, shift)
    return f"over 12 draws: lowest IoU between augmented image and augmented outlines {worst:.4f}, largest centroid shift {shift:.2f} px"


def t_targets():
    img, polys = synthetic(3)
    h, w = img.shape[:2]
    t = instance_targets(polys, h, w)
    assert t["masks"].shape == (len(polys), -(-h // 2), -(-w // 2)) and len(t["labels"]) == len(polys)
    ious = []
    for k, (c, p) in enumerate(polys):
        full = np.zeros((h + h % 2, w + w % 2), np.float32)
        full[:h, :w] = raster(p, h, w)
        half = full.reshape(full.shape[0] // 2, 2, full.shape[1] // 2, 2).mean((1, 3)) > 0.5
        m = t["masks"][k].numpy() > 0
        ious.append((half & m).sum() / max(1, (half | m).sum()))
        x1, y1, x2, y2 = t["boxes"][k].tolist()
        ys, xs = np.nonzero(m)
        assert (x1, y1, x2, y2) == (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) and int(t["labels"][k]) == c - 1
    assert min(ious) > 0.985, min(ious)
    return f"lowest IoU against the halved 0.5 µm/px raster of the evaluation: {min(ious):.4f}"


def t_cells():
    img, polys = synthetic(5)
    h, w = img.shape[:2]
    lab = cell_labels(polys, h, w, 14)
    assert lab.shape == (-(-h // 14), -(-w // 14)) and set(np.unique(lab)) <= {0, 1, 2, 3}
    inside = img[..., 0] > 127
    pad = np.zeros((lab.shape[0] * 14, lab.shape[1] * 14), bool)
    pad[:h, :w] = inside
    cov = pad.reshape(lab.shape[0], 14, lab.shape[1], 14).mean((1, 3))
    assert (cov[lab == 0] < 0.5).all() and (cov[(lab == 1) | (lab == 2)] > 0.5).all()
    assert ((cov > 0.02) & (cov < 0.98) & (lab != 3)).mean() < 0.02          # nearly every partly covered cell is an edge cell
    return f"{int((lab == 3).sum())} edge cells, {int(((lab == 1) | (lab == 2)).sum())} interior cells"


def t_model(device, head=None, control=None, um_coarse=None):
    def go():
        torch.manual_seed(0)
        ds = TrainPhotos(CFG, seed=0, limit=40)
        it = ds[ds.epoch_indices(0)[0]]
        img = it["image"].to(device)
        tgt = {k: v.to(device) for k, v in it["target"].items()}
        model = InstanceModel(CFG, encoder="hibou_b", tile=448, head=head, m2f_init="mask2former_swin_t", control=control, um_coarse=um_coarse).to(device)
        model.train()
        total, parts = model(img, tgt, generator=torch.Generator().manual_seed(0))
        assert torch.isfinite(total), parts
        total.backward()
        g_hd = sum(float(p.grad.abs().sum()) for p in model.head.parameters() if p.grad is not None)
        assert g_hd > 0, g_hd
        if control is None:
            g_ad = sum(float(p.grad.abs().sum()) for p in model.adapter.parameters() if p.grad is not None)
            g_enc = sum(float(p.grad.abs().sum()) for p in model.enc.parameters() if p.grad is not None)
            assert g_ad > 0 and g_enc == 0, (g_ad, g_enc)
            if um_coarse:                                                 # the coarse scale is really in use
                g2 = sum(float(p.grad.abs().sum()) for p in model.adapter.proj2.parameters() if p.grad is not None)
                assert g2 > 0, g2
        groups = model.param_groups(1e-4, 0.05)
        n_par = sum(p.numel() for g in groups for p in g["params"]) / 1e6
        assert n_par == sum(v.numel() for v in model.trainable_state().values()) / 1e6
        if control is not None:
            assert any(g["name"].startswith("backbone") and abs(g["lr"] - 1e-5) < 1e-12 for g in groups), [g["name"] for g in groups]
        else:
            assert all(g["name"].startswith("new") for g in groups), [g["name"] for g in groups]
        state = {k: v.clone() for k, v in model.trainable_state().items()}
        model.load_trainable(state)                                  # a checkpoint of the trained part fits back
        model.eval()
        if model.head_name == "maskrcnn":                             # the detector must not resize the photo at inference
            x = torch.rand(3, 96, 160, device=device)
            il, _ = model.head.rcnn.transform([x])
            assert tuple(il.tensors.shape[-2:]) == (96, 160) and il.image_sizes == [(96, 160)], il.image_sizes
        dets = model.predict(img, min_score=0.0)
        h, w = img.shape[-2:]
        for d in dets:
            mh, mw = d["mask"].shape
            assert d["x1"] >= 0 and d["y1"] >= 0 and d["x1"] + mw <= w and d["y1"] + mh <= h and d["label"] in (0, 1)
            assert d["mask"][0].any() and d["mask"][-1].any() and d["mask"][:, 0].any() and d["mask"][:, -1].any()   # tight crop
        return (f"{it['uid']} {h}x{w} px, {len(tgt['labels'])} objects: loss {float(total):.3f} ({', '.join(f'{k} {v:.2f}' for k, v in parts.items())}); "
                f"trained parameters {n_par:.1f} M; {len(dets)} predictions inside the frame")
    return go


def t_mask_path():
    """Annotations in the form each head predicts -> InstanceModel.finish -> 0.5 µm/px crops: IoU and position against
    the evaluation's raster of the outline (CPU)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_scoring import raw_mask2former, raw_maskrcnn
    from data import WholeImages
    ds = WholeImages(CFG, "val", limit=12)
    out = []
    for name, form, floor in (("mask2former", lambda t, h, w: raw_mask2former(t, h, w), 0.95), ("maskrcnn 28", lambda t, h, w: raw_maskrcnn(t, h, w, 28, False), 0.88),
                              ("maskrcnn 56", lambda t, h, w: raw_maskrcnn(t, h, w, 56, False), 0.93)):
        ious, dy, dx = [], [], []
        for i in range(len(ds)):
            im, polys = ds.items[i]
            h, w = im["height"], im["width"]
            tg = instance_targets(polys, h, w)
            if not len(tg["labels"]):
                continue
            dets = InstanceModel.finish(form(tg, h, w))
            assert len(dets) == len(tg["labels"]), (name, len(dets), len(tg["labels"]))
            kept = [p for c, p in polys if len(p) >= 3]
            for d, p in zip(dets, kept[:len(dets)]):
                full = raster(p, h, w)
                got = np.zeros((h, w), bool)
                mh, mw = d["mask"].shape
                got[d["y1"]:d["y1"] + mh, d["x1"]:d["x1"] + mw] = d["mask"]
                if full.sum() < 400 or not got.any():
                    continue
                ious.append((full & got).sum() / (full | got).sum())
                yf, xf = np.nonzero(full)
                yg, xg = np.nonzero(got)
                dy.append(yg.mean() - yf.mean())
                dx.append(xg.mean() - xf.mean())
        ious = np.array(ious)
        # a geometric slip (half a cell, a wrong factor) would move every object the same way: the MEAN shift must be ~0
        assert np.median(ious) > floor and abs(np.mean(dy)) < 0.25 and abs(np.mean(dx)) < 0.25, (name, float(np.median(ious)), float(np.mean(dy)), float(np.mean(dx)))
        out.append(f"{name}: median IoU {np.median(ious):.3f}, lowest {ious.min():.3f}, mean centroid shift ({np.mean(dx):+.2f}, {np.mean(dy):+.2f}) px, "
                   f"largest {max(np.abs(dx).max(), np.abs(dy).max()):.1f} px")
    return f"{len(ious)} objects of 12 validation photos; " + "; ".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-gpu", action="store_true")
    a = ap.parse_args()
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    results = []
    run("resample_tokens places tokens by position", t_resample, results)
    run("augmentation keeps outlines on the image", t_augment, results)
    run("instance targets on the decoder grid", t_targets, results)
    run("cell labels", t_cells, results)
    run("annotations through each head's mask path", t_mask_path, results)
    run("tokens land on the right pyramid cells", t_token_alignment, results)
    run("size-grouped training steps", t_epoch_groups, results)
    if not a.skip_gpu:
        run("token placement under mixed precision", t_resample_mixed_precision(device), results)
        run("Mask R-CNN head: loss, gradients, predictions", t_model(device, "maskrcnn"), results)
        run("Mask2Former head: loss, gradients, predictions", t_model(device, "mask2former"), results)
        run("two encoder scales + Mask2Former: loss, gradients, predictions", t_model(device, "mask2former", um_coarse=1.0), results)
        run("control Mask R-CNN R50-FPN (COCO)", t_model(device, control="r50"), results)
        run("control Mask2Former Swin-T (COCO)", t_model(device, control="swin_t"), results)
    for name, ok, why in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {why}", flush=True)
    n_ok = sum(ok for _, ok, _ in results)
    print(f"{n_ok}/{len(results)} tests passed")
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
