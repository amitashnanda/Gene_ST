#!/usr/bin/env python
"""Tests of the ViT-Adapter-style adapter in its reading form (src/models/fm/core/vit_adapter.py; plan).

  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/tests/test_vit_adapter.py                 all tests on the CPU (about 2 minutes)
  $PY src/models/fm/tests/test_vit_adapter.py --device 0      the whole-model test on a GPU

 1. deformable attention: with all sampling points on the query's own position it returns the plain bilinear read of
    the value map there (compared with a direct computation), for two levels of different size;
 2. positions: a token that differs from all others is read by exactly the branch cells whose centres lie on it, for
    the fine and the coarse token map, on a photo whose sides are no multiple of anything;
 3. the adapter alone: pyramid sizes for one and two encoder scales, finite values, every weight gets a gradient (the
    normalization of the queries only after the first step: the layers behind it start at zero, as in the original);
 4. whole model (Hibou-B, two encoder scales, Mask2Former): finite loss, gradients in the adapter and the head, none in
    the frozen encoder, predictions inside the photo, checkpoint round trip, the run's name.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
from common import hf_env, load_config  # noqa: E402
from data import TrainPhotos  # noqa: E402
from engine import model_name  # noqa: E402
from model import InstanceModel  # noqa: E402
from vit_adapter import MSDeformAttn, VitAdapterRead  # noqa: E402

CFG = load_config()
hf_env(CFG)


def run(name, fn, results):
    try:
        info = fn()
        results.append((name, True, info or ""))
    except Exception as e:  # noqa: BLE001
        import traceback
        results.append((name, False, traceback.format_exc().strip().split("\n")[-1][:300]))


def on_the_spot(att):
    """All sampling points on the query's own position, equal weights (offsets and their dependence on the query off)."""
    with torch.no_grad():
        att.sampling_offsets.weight.zero_()
        att.sampling_offsets.bias.zero_()
        att.attention_weights.weight.zero_()
        att.attention_weights.bias.zero_()


def t_attention():
    torch.manual_seed(0)
    att = MSDeformAttn(dim=32, n_levels=2, n_heads=4, n_points=3, ratio=0.5).double()
    on_the_spot(att)
    shapes = [(7, 9), (4, 5)]
    value = torch.randn(1, 7 * 9 + 4 * 5, 32, dtype=torch.float64)
    ref = torch.rand(1, 50, 2, 2, dtype=torch.float64)
    out = att(torch.randn(1, 50, 32, dtype=torch.float64), ref, value, shapes)
    v = att.value_proj(value)
    want, o = 0.0, 0
    for k, (h, w) in enumerate(shapes):                                  # mean over the levels of the bilinear read at the query's position
        m = v[:, o:o + h * w].transpose(1, 2).reshape(1, -1, h, w)
        want = want + F.grid_sample(m, (2 * ref[:, :, k] - 1)[:, :, None, :], mode="bilinear", padding_mode="zeros", align_corners=False)[..., 0].transpose(1, 2) / len(shapes)
        o += h * w
    d = float((out - att.output_proj(want)).abs().max())
    assert d < 1e-10, d
    return f"two levels (7 x 9 and 4 x 5), 50 queries: largest difference to the direct bilinear read {d:.1e}"


def t_positions():
    out = []
    for hd, wd, stride in ((416, 608, 7.0), (416, 608, 14.0), (352, 480, 8.0), (352, 480, 16.0)):
        hp, wp = int(np.ceil((hd - 5) / stride)), int(np.ceil((wd - 11) / stride))            # a photo a little smaller than the padded decoder image
        att = MSDeformAttn(dim=8, n_levels=1, n_heads=1, n_points=1, ratio=1.0)
        on_the_spot(att)
        with torch.no_grad():
            att.value_proj.weight.copy_(torch.eye(8)); att.value_proj.bias.zero_()
            att.output_proj.weight.copy_(torch.eye(8)); att.output_proj.bias.zero_()
        sizes = [(hd // s, wd // s) for s in (8, 16, 32)]
        pos = VitAdapterRead.centres(sizes, "cpu")
        ref = (pos / torch.tensor([wp * stride, hp * stride]))[None, :, None, :]
        r, c = hp // 3, wp // 2
        value = torch.zeros(1, hp * wp, 8)
        value[0, r * wp + c, 0] = 1.0
        got = att(torch.zeros(1, len(pos), 8), ref, value, [(hp, wp)])[0, :, 0]
        inside = (pos[:, 0] >= c * stride) & (pos[:, 0] < (c + 1) * stride) & (pos[:, 1] >= r * stride) & (pos[:, 1] < (r + 1) * stride)
        centre_dist = torch.maximum((pos[:, 0] - (c + 0.5) * stride).abs(), (pos[:, 1] - (r + 0.5) * stride).abs())
        far = centre_dist >= stride                                      # at least one whole token away: must read nothing
        assert inside.any() or stride < 8, "no branch cell centre lies on the token: the test would be empty"
        assert float(got[far].abs().max()) == 0.0, "a cell far from the token reads it"
        # bilinear reading: a centre on the token's corner still gets a quarter of it (centres can lie exactly on a token border)
        assert bool((got[inside] >= 0.25 - 1e-5).all()), "a cell whose centre lies on the token does not read it"
        best = int(got.argmax())
        assert float(centre_dist[best]) <= stride / 2 + 16, "the strongest reader is not at the token"
        out.append(f"stride {stride:g}: {int(inside.sum())} cells on the token, {int((got > 0).sum())} read it")
    return "; ".join(out)


def t_adapter():
    torch.manual_seed(0)
    info = []
    for two in (False, True):
        ad = VitAdapterRead(64, 4, 7.0, coarse_stride=14.0 if two else None, inplanes=32, n_heads=4)
        hd, wd = 352, 416
        h, w = hd - 9, wd - 20                                           # the photo; the decoder image is padded to a multiple of 32
        tok = [torch.randn(1, 64, int(np.ceil(h / 7)), int(np.ceil(w / 7))) for _ in range(4)]
        tok2 = [torch.randn(1, 64, int(np.ceil(h / 14)), int(np.ceil(w / 14))) for _ in range(4)] if two else None
        outs = ad(tok, torch.rand(1, 3, hd, wd), tok2)
        assert [tuple(o.shape) for o in outs] == [(1, 256, hd // s, wd // s) for s in (4, 8, 16, 32)], [tuple(o.shape) for o in outs]
        assert all(torch.isfinite(o).all() for o in outs)
        sum(o.pow(2).mean() for o in outs).backward()
        none = [n for n, p in ad.named_parameters() if p.grad is None]
        zero = [n for n, p in ad.named_parameters() if p.grad is not None and float(p.grad.abs().sum()) == 0.0]
        assert not none, none[:5]
        # the normalization of the queries feeds only the offset and weight layers, whose weights start at zero (as in the
        # original): it gets its first gradient once those weights have moved
        assert all("query_norm" in n for n in zero), zero[:5]
        info.append(f"{'two scales' if two else 'one scale'}: {sum(p.numel() for p in ad.parameters()) / 1e6:.2f} M weights, pyramid {[tuple(o.shape[-2:]) for o in outs]}")
        try:
            ad(tok, torch.rand(1, 3, hd, wd), None if two else tok)
            raise AssertionError("a wrong number of token scales must be refused")
        except ValueError:
            pass
    return "; ".join(info)


def t_model(device):
    def go():
        torch.manual_seed(0)
        ds = TrainPhotos(CFG, seed=0, limit=40, augment=False, he_twice=False)
        px = [ds.base.meta(i)["height"] * ds.base.meta(i)["width"] if len(ds.base.items[i][1]) >= 3 else 10 ** 12 for i in range(len(ds.base))]
        it = ds[int(np.argmin(px))]
        img = it["image"].to(device)
        tgt = {k: v.to(device) for k, v in it["target"].items()}
        kw = dict(encoder="hibou_b", tile=448, head="mask2former", m2f_init="mask2former_swin_t", um_coarse=1.0, adapter="vit")
        model = InstanceModel(CFG, **kw).to(device)
        assert type(model.adapter).__name__ == "VitAdapterRead" and model.grad_chunk is None
        assert [g["name"] for g in model.param_groups(1e-4, 0.05)] == ["new", "new_nodecay"]
        model.train()
        total, parts = model(img, tgt, generator=torch.Generator().manual_seed(0))
        assert torch.isfinite(total), parts
        total.backward()
        ga = sum(float(p.grad.abs().sum()) for p in model.adapter.parameters() if p.grad is not None)
        gh = sum(float(p.grad.abs().sum()) for p in model.head.parameters() if p.grad is not None)
        assert np.isfinite([ga, gh]).all() and ga > 0 and gh > 0 and all(p.grad is None for p in model.enc.parameters())
        model.eval()
        h, w = img.shape[-2:]
        raw = model.predict_raw(img)
        dets = model.finish(raw, 0.0)
        assert dets and all(d["x1"] >= 0 and d["y1"] >= 0 and d["x1"] + d["mask"].shape[1] <= w and d["y1"] + d["mask"].shape[0] <= h for d in dets)
        st = {k: v.clone() for k, v in model.trainable_state().items()}
        other = InstanceModel(CFG, **kw).to(device).eval()
        other.load_trainable(st)
        b = other.predict_raw(img)
        assert np.array_equal(raw["scores"], b["scores"]) and np.array_equal(raw["logits"], b["logits"]), "a reloaded model must predict the same"
        s = dict(encoder="hibou_l", tile=448, head="mask2former", um_enc=0.5, um_coarse=1.0, no_tokens=False, no_stem=False, control=None, mask_size=28, variant="raw")
        assert model_name({**s, "adapter": "vit"}) == "hibou_l_t448_um0.5+1_mask2former_vitad" and model_name({**s, "adapter": "light"}) == "hibou_l_t448_um0.5+1_mask2former"
        try:
            InstanceModel(CFG, **{**kw, "use_stem": False})
            raise AssertionError("the ViT-Adapter-style adapter without its convolution branch must be refused")
        except ValueError:
            pass
        n_ad = sum(p.numel() for p in model.adapter.parameters()) / 1e6
        return (f"{it['uid']} {h} x {w} px: adapter {n_ad:.2f} M weights, loss {float(total):.3f}; gradients in the adapter and the head, none in the frozen encoder; "
                f"{len(dets)} raw predictions, all inside the photo; reloaded model predicts the same; run name ends with _vitad")
    return go


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--only", nargs="*", type=int)
    a = ap.parse_args()
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    tests = [(1, "deformable attention against a direct computation", t_attention), (2, "positions of the branch's cells on the token maps", t_positions),
             (3, "the adapter alone", t_adapter), (4, "whole model with the ViT-Adapter-style adapter (Hibou-B)", t_model(device))]
    results = []
    for k, name, fn in tests:
        if a.only and k not in a.only:
            continue
        run(f"{k}. {name}", fn, results)
        print(f"{'PASS' if results[-1][1] else 'FAIL'}  {results[-1][0]}  {results[-1][2]}", flush=True)
    n_ok = sum(ok for _, ok, _ in results)
    print(f"{n_ok}/{len(results)} tests passed")
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
