#!/usr/bin/env python
"""Tests of the shared whole-photo code (src/genest/photo) used by src/models/maskrcnn, src/models/mask2former and src/models/unet. CPU only.

  cd Gene_ST;  /path/to/envs/spatial/bin/python src/genest/tests/test_photo.py

1. image sets: the IHC-normalized set holds the same photos, ids, sizes and outlines as the raw set, in other colours;
   both are scored against one ground-truth file;
2. augmentation: the outlines follow the image through zoom, flips and the quarter turn;
3. instance targets: masks on the working grid equal the outlines rasterized at 0.5 µm/px and halved;
4. the working image: 1.0 µm/px, padded to a multiple of 32, for even and odd photo sizes;
5. size-grouped training steps: every photo once per epoch, complete groups of similar size;
6. the averaged-weights file: the mean of states; one state gives itself back;
7. settings: a model folder's config must point to runs/<model>/v3 and results/<model>/v3;
8. the learning-rate rule: warm-up, then polynomial decay to 1 %.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "models"), str(Path(__file__).resolve().parents[2])]
from genest.photo.average import average_states  # noqa: E402
from genest.photo.common import load_config  # noqa: E402
from genest.photo.data import TrainPhotos, WholeImages, augment, instance_targets  # noqa: E402
from genest.photo.model import PhotoModel  # noqa: E402
from genest.photo.testing import raster, report, run  # noqa: E402
from genest.photo.train import lr_factor  # noqa: E402

SRC = Path(__file__).resolve().parents[2]
CFG = load_config(SRC / "models" / "maskrcnn")                # any model folder: the data settings are the same


def synthetic(seed=0, h=1210, w=1630, n=6):
    """A photo whose pixels are 255 inside n blobs of crypt size (ellipse outlines as polygons) and 0 outside."""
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


def t_image_sets():
    raw, nrm = WholeImages(CFG, "val", limit=6), WholeImages(CFG, "val", limit=6, variant="reinhard_ihc")
    assert raw.gt_path == nrm.gt_path and raw.root != nrm.root and nrm.root.name == "reinhard_ihc_0.5um" and raw.root.name == "raw_0.5um"
    diff = []
    for i in range(len(raw)):
        a, b = raw[i], nrm[i]
        assert a["uid"] == b["uid"] and a["image_id"] == b["image_id"] and a["image"].shape == b["image"].shape and len(a["polys"]) == len(b["polys"])
        assert all(ca == cb and np.array_equal(pa, pb) for (ca, pa), (cb, pb) in zip(a["polys"], b["polys"]))
        diff.append(float((a["image"].float() - b["image"].float()).abs().mean()))
    assert max(diff) > 1.0, diff                                   # the colours do differ
    tr = TrainPhotos(CFG, seed=0, limit=6, variant="reinhard_ihc")
    assert tr.base.root == nrm.root and tr.base.variant == "reinhard_ihc"
    n = {v: (len(WholeImages(CFG, "train", variant=v)), len(WholeImages(CFG, "val", variant=v))) for v in ("raw", "reinhard_ihc")}
    assert n["raw"] == n["reinhard_ihc"] == (1764, 245), n
    return f"both sets: 1,764 training and 245 validation photos; 6 photos compared: same ids, sizes and outlines, mean colour difference {min(diff):.1f} to {max(diff):.1f} grey levels"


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
        worst = min(worst, (want & got).sum() / max(1, (want | got).sum()))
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


def t_working_image():
    out = []
    for h, w in ((640, 960), (641, 963), (1213, 1657)):
        img = torch.rand(3, h, w)
        dimg, (hd, wd) = PhotoModel.grids(img)
        assert (hd, wd) == (-(-h // 2), -(-w // 2)) and dimg.shape[-2] % 32 == 0 and dimg.shape[-1] % 32 == 0
        assert dimg.shape[-2] - hd < 32 and dimg.shape[-1] - wd < 32
        ref = torch.nn.functional.avg_pool2d(img[None, :, : h - h % 2, : w - w % 2], 2)
        assert torch.allclose(dimg[..., : h // 2, : w // 2], ref, atol=1e-6)            # a working pixel = the mean of 2 x 2 photo pixels
        out.append(f"{h}x{w} -> {hd}x{wd} (padded {tuple(dimg.shape[-2:])})")
    return "; ".join(out)


def t_epoch_groups():
    ds = TrainPhotos(CFG, seed=0, variant="reinhard_ihc")
    assert len(ds.base) == 1764 and len(ds) == 2083, (len(ds.base), len(ds))
    groups = ds.epoch_groups(3, group=4, chunk=64)
    flat = [i for g in groups for i in g]
    assert all(len(g) == 4 for g in groups) and len(groups) == -(-len(ds) // 4)
    assert set(flat) == set(ds.epoch_indices(3)) and len(flat) - len(set(flat)) <= 3
    assert groups == ds.epoch_groups(3, group=4, chunk=64) and groups != ds.epoch_groups(4, group=4, chunk=64)
    area = lambda i: ds.base.meta(ds.order[i % 1_000_000])["height"] * ds.base.meta(ds.order[i % 1_000_000])["width"]  # noqa: E731
    ratio = np.array([max(map(area, g)) / np.mean(list(map(area, g))) for g in groups])
    assert ratio.mean() < 1.25, ratio.mean()
    return f"1,764 training photos, 2,083 per epoch (H&E twice): {len(groups)} steps of 4 photos; largest photo of a step is on average {ratio.mean():.2f} x the step's mean"


def t_average():
    g = torch.Generator().manual_seed(0)
    a = {"w": torch.randn(4, 3, generator=g), "b": torch.randn(3, generator=g).half(), "n": torch.tensor([5])}
    b = {"w": torch.randn(4, 3, generator=g), "b": torch.randn(3, generator=g).half(), "n": torch.tensor([9])}
    one, n1 = average_states([a])
    two, n2 = average_states(iter([a, b]))
    assert n1 == 1 and all(torch.equal(one[k], a[k]) for k in a)                          # one file gives that file back
    assert n2 == 2 and torch.allclose(two["w"], (a["w"] + b["w"]) / 2) and two["b"].dtype == torch.float16 and int(two["n"]) == 9
    try:
        average_states([a, {"w": torch.zeros(2, 2), "b": a["b"], "n": a["n"]}])
        raise AssertionError("states of different shapes were averaged")
    except ValueError:
        pass
    return "one state gives itself back; two states give their mean in the source precision; different shapes are refused"


def t_config_guard():
    for m in ("maskrcnn", "mask2former", "unet"):
        c = load_config(SRC / "models" / m)
        assert c["paths"]["runs"].endswith(f"/runs/{m}/v3") and c["paths"]["results"].endswith(f"/results/{m}/v3") and c["defaults"]["variant"] == "reinhard_ihc"
        assert (c["defaults"]["epochs"], c["defaults"]["patience"]) == (200, 50)
    with tempfile.TemporaryDirectory() as d:
        bad = Path(d) / "maskrcnn"
        (bad / "configs").mkdir(parents=True)
        (bad / "configs" / "config.yaml").write_text((SRC / "models" / "maskrcnn" / "configs" / "config.yaml").read_text().replace("/runs/maskrcnn/v3", "/runs/fm/v3"))
        try:
            load_config(bad)
            raise AssertionError("a config that writes runs into another model's folder was accepted")
        except SystemExit:
            pass
    return "the three model folders write to runs/<model>/v3 and results/<model>/v3 (200 epochs, patience 50, IHC-normalized photos); another folder is refused"


def t_lr_rule():
    total, warm = 1000, 100
    f = [lr_factor(s, total, warm) for s in range(total)]
    assert abs(f[0] - 0.01) < 1e-9 and abs(f[warm - 1] - 1.0) < 1e-9 and abs(f[warm] - 1.0) < 1e-9
    assert all(x >= y for x, y in zip(f[warm:], f[warm + 1:])) and min(f[warm:]) >= 0.01 and f[-1] < 0.02
    return f"factor {f[0]:.2f} at the first step, 1.00 after the warm-up, {f[total // 2]:.2f} half-way, {f[-1]:.3f} at the end"


def main():
    results = []
    run("image sets: raw and IHC-normalized", t_image_sets, results)
    run("augmentation keeps outlines on the image", t_augment, results)
    run("instance targets on the working grid", t_targets, results)
    run("working image at 1.0 µm/px", t_working_image, results)
    run("size-grouped training steps", t_epoch_groups, results)
    run("averaged weights", t_average, results)
    run("settings: v3 folders of each model only", t_config_guard, results)
    run("learning-rate rule", t_lr_rule, results)
    sys.exit(report(results))


if __name__ == "__main__":
    main()
