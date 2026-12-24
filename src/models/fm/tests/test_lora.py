#!/usr/bin/env python
"""Tests of the LoRA fine-tuning path, the start from another run's weights, the averaged file and the image-set option.

  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/tests/test_lora.py --skip-gpu                 the tests that need no GPU (about 3 minutes)
  $PY src/models/fm/tests/test_lora.py --device 0                 all tests; the last ones use the real encoders on a GPU
        [--frozen-run runs/fm/v3/hibou_l/<run>]                    the finished frozen run the fine-tuning starts from

Without a GPU
 1. LoRA layer: no effect at the start, the update it stands for, dropout only in training;
 2. gradients through the tile stitcher (small random ViT, float64): the memory-saving path (tiles in checkpointed
    segments) gives the gradients of an ordinary pass, with dropout on, for two tile offsets and any segment size;
 3. the averaged file: plain mean of ordinary weights; for LoRA the exact mean of the weight updates; one file -> itself;
 4. the image-set option: another image set gives the same photos, sizes and outlines as raw RGB, other colours;
 5. run names and the settings of runs made before these options existed;
 6. the real Hibou-L: 1,572,864 LoRA weights in 48 layers, nothing else trainable, tokens identical to the frozen encoder's;
10. a gradient that is not finite leaves the optimizer step out (and is counted) instead of turning the weights into NaN.
On a GPU
 7. whole model with LoRA (Hibou-B, two encoder scales, Mask2Former): optimizer groups, gradients in the LoRA matrices of
    every block and from each encoder scale alone, none in the pretrained weights, only the intended weights change in
    a step, checkpoint round trip, start from weights without LoRA, averaged file loaded, predictions with LoRA at zero
    equal the frozen model's;
 8. the real Hibou-L model: gradients of the memory-saving path against an ordinary pass, and the memory of both;
 9. the frozen run's best.pt through today's code, without and with LoRA added, against the predictions that run stored.
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
import stitch as stitch_mod  # noqa: E402
from common import hf_env, load_config  # noqa: E402
from data import TrainPhotos, WholeImages  # noqa: E402
from encoders import Encoder, LoRALinear  # noqa: E402
from engine import build_model, lora_settings, model_name, predict_photos  # noqa: E402
from model import InstanceModel  # noqa: E402
from stitch import Stitcher  # noqa: E402

CFG = load_config()
hf_env(CFG)
FROZEN_RUN = "hibou_l_t448_um0.5+1_mask2former_s0_20261121_011948"


def run(name, fn, results):
    try:
        info = fn()
        results.append((name, True, info or ""))
    except Exception as e:  # noqa: BLE001
        import traceback
        results.append((name, False, traceback.format_exc().strip().split("\n")[-1][:300]))


class plain_pass:
    """Inside: the stitcher's encoder segments run as ordinary autograd (all activations kept): the reference."""

    def __enter__(self):
        self.real = stitch_mod.checkpoint
        stitch_mod.checkpoint = lambda fn, *a, **k: fn(*a)

    def __exit__(self, *exc):
        stitch_mod.checkpoint = self.real


def tiny_encoder(lora=None, depth=4, dim=64, heads=4, registers=4, patch=14, seed=0):
    """A small random ViT of the class Hibou uses (no weights file needed), wrapped as src/models/fm's Encoder, in float64."""
    from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
    torch.manual_seed(seed)
    c = Dinov2WithRegistersConfig(hidden_size=dim, num_hidden_layers=depth, num_attention_heads=heads, mlp_ratio=4, patch_size=patch, image_size=4 * patch,
                                  num_register_tokens=registers)
    c._attn_implementation = "sdpa"
    e = Encoder.__new__(Encoder)
    nn.Module.__init__(e)
    e.name, e.patch, e.dim, e.depth, e.registers, e.kind, e.source, e.lora = "tiny", patch, dim, depth, registers, "hf_dinov2", "random", None
    e.layers = list(range(1, depth + 1))
    e.register_buffer("mean", torch.full((1, 3, 1, 1), 0.5), persistent=False)
    e.register_buffer("std", torch.full((1, 3, 1, 1), 0.25), persistent=False)
    e.model = Dinov2WithRegistersModel(c).eval()
    e.model.requires_grad_(False)
    if lora:
        e.add_lora(**lora)
    return e.double()


def t_lora_layer():
    torch.manual_seed(0)
    base = nn.Linear(8, 6).double()
    base.requires_grad_(False)
    m = LoRALinear(base, rank=4, alpha=8, dropout=0.5).double()
    x = torch.randn(5, 3, 8, dtype=torch.float64)
    assert torch.equal(m(x), base(x)), "at the start the layer must equal the frozen one"
    with torch.no_grad():
        m.lora_B.normal_()
    want = base(x) + x @ (m.lora_B @ m.lora_A).T * 2.0                       # scale = alpha / rank = 2
    assert torch.allclose(m(x), want, atol=1e-12) and torch.allclose(m.delta(), (m.lora_B @ m.lora_A) * 2.0)
    assert torch.equal(m(x), m(x))                                           # no dropout outside training
    m.drop = True
    a, b = m(x), m(x)
    assert not torch.equal(a, b) and not torch.allclose(a, want)             # dropout in training
    assert [n for n, p in m.named_parameters() if p.requires_grad] == ["lora_A", "lora_B"]
    return "equal to the frozen layer at the start; update = (alpha / rank) B A; dropout only in training; only A and B are trained"


def t_gradients():
    """Small random ViT, float64, CPU. Tiles of 56 px (4 x 4 tokens); a 190 x 250 px image has about 20 tiles."""
    lora = dict(rank=4, alpha=4, dropout=0.1)
    enc = tiny_encoder(lora)
    with torch.no_grad():
        for m in enc.lora_layers():                                         # B away from zero: A gets gradients too
            m.lora_B.normal_(std=0.05)
    st = Stitcher(enc, tile=56, tile_batch=64, amp=False)
    g = torch.Generator().manual_seed(1)
    img = torch.rand(3, 190, 250, generator=g, dtype=torch.float64)
    params = [p for p in enc.parameters() if p.requires_grad]
    assert len(params) == 4 * 2 * 2 and all("lora_" in n for n, p in enc.named_parameters() if p.requires_grad)
    wts = {}

    def grads(chunk, plain, seed, drop):
        enc.lora_dropout(drop)
        enc.zero_grad(set_to_none=True)
        torch.manual_seed(100 + seed)                                       # the random numbers of dropout
        gen = torch.Generator().manual_seed(seed)                           # the tile offset
        if plain:
            with plain_pass():
                toks = st.tokens(img, overlap=0.0, phase="random", generator=gen, grad_chunk=chunk)
        else:
            toks = st.tokens(img, overlap=0.0, phase="random", generator=gen, grad_chunk=chunk)
        for k, t in enumerate(toks):
            if (k, tuple(t.shape)) not in wts:
                wts[(k, tuple(t.shape))] = torch.randn(t.shape, generator=torch.Generator().manual_seed(k), dtype=torch.float64)
        loss = sum((t * wts[(k, tuple(t.shape))]).sum() for k, t in enumerate(toks))
        loss.backward()
        return float(loss), torch.cat([p.grad.reshape(-1) for p in params]), [float(p.grad.abs().sum()) for p in params]

    worst_drop = worst_chunk = 0.0
    for seed in (0, 1):                                                     # two tile offsets
        la, ga, per = grads(3, False, seed, True)                           # memory-saving path, dropout on
        lb, gb, _ = grads(3, True, seed, True)                              # ordinary pass, the same segments and random numbers
        assert min(per) > 0 and torch.isfinite(ga).all(), per
        worst_drop = max(worst_drop, float((ga - gb).abs().max() / gb.abs().max()), abs(la - lb) / abs(lb))
        _, gn, _ = grads(3, False, seed, False)                             # dropout off: must be a different gradient
        assert float((ga - gn).abs().max() / gn.abs().max()) > 1e-3, "dropout had no effect in training"
        ref = grads(10_000, True, seed, False)[1]                           # one ordinary pass over all tiles, no dropout
        for chunk in (1, 3, 7, 10_000):                                     # the segment size must not matter
            worst_chunk = max(worst_chunk, float((grads(chunk, False, seed, False)[1] - ref).abs().max() / ref.abs().max()))
    assert worst_drop < 1e-9 and worst_chunk < 1e-9, (worst_drop, worst_chunk)
    # nothing is recorded when gradients are off, and the frozen path is untouched
    enc.zero_grad(set_to_none=True)
    with torch.no_grad():
        t0 = st.tokens(img, overlap=0.5, grad_chunk=3)
    assert not any(t.requires_grad for t in t0) and not any(t.requires_grad for t in st.tokens(img, overlap=0.5))
    assert all(p.grad is None for n, p in enc.named_parameters() if not p.requires_grad)
    return (f"largest relative difference to an ordinary pass: {worst_drop:.1e} with dropout on (two tile offsets), "
            f"{worst_chunk:.1e} over segment sizes 1, 3, 7 and all tiles; gradients reach A and B of all {len(params) // 2} LoRA layers")


def t_average():
    avg = importlib.import_module("average_checkpoints")
    g = torch.Generator().manual_seed(0)
    states = []
    for k in range(3):
        states.append({"adapter.w": torch.randn(4, 5, generator=g), "head.count": torch.tensor([k], dtype=torch.int64),
                       "enc.x.query.lora_A": torch.randn(2, 7, generator=g), "enc.x.query.lora_B": torch.randn(6, 2, generator=g)})
    mean, n = avg.average_states(iter(states))
    assert n == 3 and torch.allclose(mean["adapter.w"], sum(s["adapter.w"] for s in states) / 3, atol=1e-6) and int(mean["head.count"]) == 2
    A, B = mean["enc.x.query.lora_A"], mean["enc.x.query.lora_B"]
    assert tuple(A.shape) == (6, 7) and tuple(B.shape) == (6, 6)
    want = sum(s["enc.x.query.lora_B"] @ s["enc.x.query.lora_A"] for s in states) / 3
    naive = (sum(s["enc.x.query.lora_B"] for s in states) / 3) @ (sum(s["enc.x.query.lora_A"] for s in states) / 3)
    err, err_naive = float((B @ A - want).abs().max()), float((naive - want).abs().max())
    assert err < 1e-5 and err_naive > 0.05, (err, err_naive)
    one, _ = avg.average_states(iter(states[:1]))
    assert all(torch.equal(one[k], states[0][k]) for k in states[0])
    try:
        avg.average_states(iter([states[0], {**states[1], "adapter.w": torch.zeros(3, 5)}]))
        raise AssertionError("files with different tensors must be refused")
    except ValueError:
        pass
    return (f"ordinary weights: plain mean; LoRA: joined matrices give the mean of the updates (largest error {err:.1e}; "
            f"averaging A and B separately would be off by {err_naive:.2f}); one file gives itself back")


def t_variant():
    raw = WholeImages(CFG, "val", limit=8)
    var = WholeImages(CFG, "val", limit=8, variant="reinhard_ihc")
    assert raw.gt_path == var.gt_path and raw.root != var.root and var.root.name == "reinhard_ihc_0.5um", (raw.root, var.root)
    diff = []
    for i in range(len(raw)):
        a, b = raw[i], var[i]
        assert a["uid"] == b["uid"] and a["image_id"] == b["image_id"] and a["image"].shape == b["image"].shape and a["size05"] == b["size05"]
        assert len(a["polys"]) == len(b["polys"]) and all(ca == cb and np.array_equal(pa, pb) for (ca, pa), (cb, pb) in zip(a["polys"], b["polys"]))
        diff.append(float((a["image"].float() - b["image"].float()).abs().mean()))
    assert min(diff) > 0.5, diff                                             # the colours do differ
    ta, tb = TrainPhotos(CFG, seed=0, limit=8), TrainPhotos(CFG, seed=0, limit=8, variant="reinhard_ihc")
    k = ta.epoch_indices(2)[0]
    xa, xb = ta[k], tb[k]
    assert xa["uid"] == xb["uid"] and all(torch.equal(xa["target"][f], xb["target"][f]) for f in ("masks", "boxes", "labels"))
    try:
        WholeImages(CFG, "val", limit=1, variant="native")
        raise AssertionError("an unknown image set must be refused")
    except ValueError:
        pass
    return (f"8 validation photos: same photos, sizes and outlines; mean colour difference {np.mean(diff):.1f} of 255 (lowest {min(diff):.1f}); "
            "training targets identical under the same augmentation; ground-truth file = the raw set's")


def t_names():
    train = importlib.import_module("train")
    run_dir = Path(CFG["paths"]["runs"]) / "hibou_l" / FROZEN_RUN
    s = train.stored_settings(run_dir)
    assert lora_settings(s) is None and s["variant"] == "raw" and s["init_from"] is None and s["avg_first_epoch"] == 20 and s["enc_lr"] is None
    assert model_name(s) == "hibou_l_t448_um0.5+1_mask2former" and FROZEN_RUN.startswith(model_name(s) + "_s0_")
    lo = {**s, "lora_rank": 16, "lora_alpha": 16.0, "lora_dropout": 0.1}
    assert model_name(lo) == "hibou_l_t448_um0.5+1_mask2former_lora16" and lora_settings(lo) == dict(rank=16, alpha=16.0, dropout=0.1)
    assert model_name({**s, "variant": "reinhard_ihc"}) == "hibou_l_t448_um0.5+1_mask2former_reinhard_ihc"
    assert model_name({**lo, "variant": "reinhard_ihc"}) == "hibou_l_t448_um0.5+1_mask2former_lora16_reinhard_ihc"
    assert model_name({**s, "control": "r50"}) == "ctrl_r50"
    return "the frozen run's settings build a frozen model under its old name; LoRA runs are named ..._lora16, normalized-image runs ..._reinhard_ihc"


def t_real_encoder():
    torch.manual_seed(0)
    frozen = Encoder(CFG, "hibou_l", layers=[6, 12, 18, 24])
    lora = Encoder(CFG, "hibou_l", layers=[6, 12, 18, 24], lora=dict(rank=16, alpha=16, dropout=0.1))
    n = sum(p.numel() for p in lora.parameters() if p.requires_grad)
    assert n == 1_572_864 == lora.lora["weights"] and lora.lora["layers"] == 48 and len(lora.lora_layers()) == 48, (n, lora.lora)
    assert all(n.rsplit(".", 1)[-1] in ("lora_A", "lora_B") for n, p in lora.named_parameters() if p.requires_grad)
    assert not any(p.requires_grad for p in frozen.parameters())
    assert sum(p.numel() for p in lora.parameters()) - n == sum(p.numel() for p in frozen.parameters())
    x = torch.rand(1, 3, 224, 224)
    with torch.no_grad():
        a, b = frozen(x), lora(x)
        lora.lora_dropout(True)                                              # with B = 0 even dropout changes nothing
        c = lora(x)
    d = max(float((u - v).abs().max()) for u, v in zip(a, b))
    d2 = max(float((u - v).abs().max()) for u, v in zip(a, c))
    assert d == 0.0 and d2 == 0.0, (d, d2)
    return f"{n:,} trained weights in 48 layers (query and value of 24 blocks) = {n / sum(p.numel() for p in frozen.parameters()):.2%} of Hibou-L; tokens identical to the frozen encoder's"


def t_nonfinite_guard():
    train = importlib.import_module("train")
    sync = train.Sync(1, "cpu")
    w = [nn.Parameter(torch.ones(3)), nn.Parameter(torch.ones(2, 2))]
    w[0].grad, w[1].grad = torch.tensor([1.0, 2.0, 3.0]), torch.full((2, 2), 4.0)
    assert sync.grads(w, 2) == 2 and torch.allclose(w[0].grad, torch.tensor([0.5, 1.0, 1.5])) and torch.allclose(w[1].grad, torch.full((2, 2), 2.0))
    assert sync.bad_steps == 0
    for bad in (float("nan"), float("inf")):
        w[0].grad, w[1].grad = torch.tensor([1.0, bad, 3.0]), torch.full((2, 2), 4.0)
        assert sync.grads(w, 1) == 0                                        # the caller steps only when this is not 0
    assert sync.bad_steps == 2
    w[0].grad, w[1].grad = None, torch.full((2, 2), 4.0)                    # a weight without a gradient counts as zero
    assert sync.grads(w, 1) == 1 and torch.equal(w[0].grad, torch.zeros(3)) and sync.bad_steps == 2
    # what the guard prevents: clipping a gradient with one NaN makes every gradient NaN
    w[0].grad, w[1].grad = torch.tensor([1.0, float("nan"), 3.0]), torch.full((2, 2), 4.0)
    torch.nn.utils.clip_grad_norm_(w, 0.01)
    assert torch.isnan(w[1].grad).all()
    return "finite gradients are averaged as before; a NaN or infinite value returns 0 photos (no step) and is counted; without the guard one NaN would spread to every weight at the clip"


def t_model_lora(device):
    def go():
        torch.manual_seed(0)
        ds = TrainPhotos(CFG, seed=0, limit=40)
        it = ds[ds.epoch_indices(0)[0]]
        img = it["image"].to(device)
        tgt = {k: v.to(device) for k, v in it["target"].items()}
        kw = dict(encoder="hibou_b", tile=448, head="mask2former", m2f_init="mask2former_swin_t", um_coarse=1.0)
        model = InstanceModel(CFG, lora=dict(rank=8, alpha=8, dropout=0.1), enc_chunk=4, **kw).to(device)
        frozen_w = {n: p.detach().clone() for n, p in model.enc.named_parameters() if not p.requires_grad}
        groups = model.param_groups(1e-5, 0.05, 0.1, enc_lr=1e-4)
        assert [g["name"] for g in groups] == ["new", "new_nodecay", "encoder"], [g["name"] for g in groups]
        assert [g["lr"] for g in groups] == [1e-5, 1e-5, 1e-4] and groups[2]["weight_decay"] == 0.05
        ids = [id(p) for g in groups for p in g["params"]]
        trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
        assert len(ids) == len(set(ids)) == len(trained), "every trained weight must be in exactly one optimizer group"
        assert sum(p.numel() for p in groups[2]["params"]) == 12 * 2 * 2 * 8 * 768
        before = {n: p.detach().clone() for n, p in trained.items()}
        opt = torch.optim.AdamW(groups)
        layers = model.enc.lora_layers()
        model.train()
        assert all(m.drop for m in layers) and not model.enc.training and not model.enc.model.training
        total, parts = model(img, tgt, generator=torch.Generator().manual_seed(0))
        assert torch.isfinite(total), parts
        total.backward()
        gB, gA = [float(m.lora_B.grad.abs().sum()) for m in layers], [float(m.lora_A.grad.abs().sum()) for m in layers]
        assert np.isfinite(gB).all() and min(gB) > 0 and max(gA) == 0.0, (gB, gA)      # B = 0: A cannot get a gradient yet
        assert all(p.grad is None for n, p in model.enc.named_parameters() if not p.requires_grad)
        assert sum(float(p.grad.abs().sum()) for p in model.adapter.parameters()) > 0 and sum(float(p.grad.abs().sum()) for p in model.head.parameters() if p.grad is not None) > 0
        opt.step()
        opt.zero_grad(set_to_none=True)
        assert all(torch.equal(p, frozen_w[n]) for n, p in model.enc.named_parameters() if not p.requires_grad), "a pretrained weight changed"
        moved = [n for n, p in trained.items() if not torch.equal(p, before[n])]
        still = [n for n in trained if n not in moved]
        assert all(n.endswith("lora_A") for n in still if n.startswith("enc.")) and sum(n.endswith("lora_B") for n in moved) == len(layers), still[:5]
        total2, _ = model(img, tgt, generator=torch.Generator().manual_seed(1))       # another tile offset
        total2.backward()
        gA2, gB2 = [float(m.lora_A.grad.abs().sum()) for m in layers], [float(m.lora_B.grad.abs().sum()) for m in layers]
        assert np.isfinite(gA2 + gB2).all() and min(gA2) > 0 and min(gB2) > 0, (gA2, gB2)
        model.zero_grad(set_to_none=True)
        eimg, dimg, (hd, wd) = model.grids(model.to_float(img))
        for x in (eimg, dimg[0, :, :hd, :wd]):                                         # each encoder scale alone
            sum(t.float().pow(2).mean() for t in model.encode(x, True, torch.Generator().manual_seed(2))).backward()
            g = [float(m.lora_B.grad.abs().sum()) for m in layers]
            assert np.isfinite(g).all() and min(g) > 0, g
            model.zero_grad(set_to_none=True)
        # ---- checkpoints
        st = {k: v.clone() for k, v in model.trainable_state().items()}
        assert sum(k.endswith(("lora_A", "lora_B")) for k in st) == 2 * len(layers) and set(st) == set(trained)
        model.load_trainable(st)
        part = {k: v for k, v in st.items() if not k.startswith("enc.")}
        try:
            model.load_trainable(part)
            raise AssertionError("weights without the LoRA matrices must be refused outside a start from another run")
        except RuntimeError:
            pass
        kept = model.load_trainable(part, init=True)
        assert len(kept) == 2 * len(layers)
        try:
            model.load_trainable({**part, "adapter.nonsense": torch.zeros(1)}, init=True)
            raise AssertionError("an unknown tensor must be refused")
        except RuntimeError:
            pass
        # ---- the averaged file of two states: twice the rank, the mean of the two updates
        avg = importlib.import_module("average_checkpoints")
        g = torch.Generator().manual_seed(5)
        two = [{k: v + 0.02 * torch.randn(v.shape, generator=g).to(v) for k, v in st.items()} for _ in range(2)]
        mean, _ = avg.average_states(iter(two))
        model.load_trainable(mean)
        name = next(n for n, m in model.named_modules() if m is layers[0])
        want = sum(s[name + ".lora_B"] @ s[name + ".lora_A"] for s in two) / 2 * layers[0].scale
        err = float((layers[0].delta() - want).abs().max() / want.abs().max())
        assert tuple(layers[0].lora_A.shape) == (16, 768) and tuple(layers[0].lora_B.shape) == (768, 16) and err < 1e-4, (layers[0].lora_A.shape, err)
        model.eval()
        assert len(model.predict(img, min_score=0.0)) > 0                               # the wider matrices work
        model.load_trainable(st)
        assert tuple(layers[0].lora_A.shape) == (8, 768)
        # ---- LoRA at zero predicts what the frozen model with the same adapter and head predicts
        with torch.no_grad():
            for m in layers:
                m.lora_B.zero_()
        assert not any(m.drop for m in layers)
        r1, r2 = model.predict_raw(img), model.predict_raw(img)
        assert np.array_equal(r1["scores"], r2["scores"]) and np.array_equal(r1["logits"], r2["logits"])
        fz = InstanceModel(CFG, **kw).to(device).eval()
        fz.load_trainable({k: v for k, v in model.trainable_state().items() if not k.startswith("enc.")})
        r3 = fz.predict_raw(img)
        d = float(np.abs(r1["scores"] - r3["scores"]).max())
        assert d < 1e-4 and np.array_equal(r1["labels"], r3["labels"]), d
        return (f"{it['uid']} {tuple(img.shape[-2:])} px: loss {float(total):.3f}; groups new / new_nodecay / encoder; gradients in B of all {len(layers)} LoRA "
                f"layers at the start (A zero, as it must be with B = 0) and in A and B after one step, also from each encoder scale alone; "
                f"pretrained weights untouched; averaged file loads at rank 16 (update error {err:.1e}); "
                f"with LoRA at zero the scores differ from the frozen model's by at most {d:.1e}")
    return go


def t_real_gradients(device):
    """Hibou-L, two scales, Mask2Former, mixed precision, on a small photo: the memory-saving path against an ordinary pass."""
    def go():
        torch.manual_seed(0)
        ds = TrainPhotos(CFG, seed=0, he_twice=False, augment=False)
        px = np.array([ds.base.meta(i)["height"] * ds.base.meta(i)["width"] for i in range(len(ds.base))])
        nobj = np.array([len(ds.base.items[i][1]) for i in range(len(ds.base))])
        k = int(min((i for i in range(len(px)) if nobj[i] >= 3 and px[i] >= 600_000), key=lambda i: px[i]))
        it = ds[k]
        img = it["image"].to(device)
        tgt = {kk: v.to(device) for kk, v in it["target"].items()}
        model = InstanceModel(CFG, encoder="hibou_l", tile=448, head="mask2former", um_coarse=1.0, lora=dict(rank=16, alpha=16, dropout=0.1), enc_chunk=2).to(device)
        layers = model.enc.lora_layers()
        with torch.no_grad():
            for m in layers:
                m.lora_B.normal_(std=1e-3)
        params = [p for m in layers for p in (m.lora_A, m.lora_B)]
        assert sum(p.numel() for p in params) == 1_572_864
        model.train()

        def grads(plain, drop=True):
            model.enc.lora_dropout(drop)
            model.zero_grad(set_to_none=True)
            torch.manual_seed(7)
            torch.cuda.manual_seed_all(7)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            if plain:
                with plain_pass():
                    loss, _ = model(img, tgt, generator=torch.Generator().manual_seed(3))
                    loss.backward()
            else:
                loss, _ = model(img, tgt, generator=torch.Generator().manual_seed(3))
                loss.backward()
            return float(loss), torch.cat([p.grad.reshape(-1) for p in params]).double(), torch.cuda.max_memory_allocated(device) / 1e9

        la, ga, ma = grads(False)
        lb, gb, mb = grads(True)
        la2, ga2, _ = grads(False)                                           # the same path twice: how repeatable is the GPU itself?
        _, gn, _ = grads(False, drop=False)
        rel = float((ga - gb).norm() / gb.norm())
        rep = float((ga - ga2).norm() / ga.norm())
        eff = float((ga - gn).norm() / gn.norm())
        per = [float(m.lora_B.grad.abs().sum()) for m in layers]
        assert torch.isfinite(ga).all() and min(per) > 0, per
        assert abs(la - lb) / abs(lb) < 1e-3 and rel < max(0.02, 5 * rep) and eff > 5 * max(rel, 1e-4) and ma < 0.8 * mb, (la, lb, rel, rep, eff, ma, mb)
        g = stitch_tiles(model, img)
        return (f"{it['uid']} {tuple(img.shape[-2:])} px ({g} encoder tiles, segments of 2): loss {la:.4f} against {lb:.4f}; gradients differ from an ordinary "
                f"pass by {rel:.1e} of their size (the same path twice: {rep:.1e}; dropout on against off: {eff:.2f}); "
                f"peak memory {ma:.1f} GB against {mb:.1f} GB; all 48 LoRA layers get gradients")
    return go


def stitch_tiles(model, img):
    h, w = img.shape[-2:]
    a = model.stitch.grid(h, w, 0.0)
    b = model.stitch.grid(-(-h // 2), -(-w // 2), 0.0)
    return a["ny"] * a["nx"] + b["ny"] * b["nx"]


def t_frozen_run(device, run_dir, n=8):
    """The frozen run's best.pt, through today's code, against the predictions its own scoring stored."""
    def go():
        from pycocotools import mask as mu
        train = importlib.import_module("train")
        s = train.stored_settings(run_dir)
        stored = {}
        for d in json.loads((run_dir / "eval" / "best" / "predictions_val.json").read_text()):
            stored.setdefault(d["image_id"], []).append(d)
        ds = WholeImages(CFG, "val", limit=n)
        ck = torch.load(run_dir / "weights" / "best.pt", map_location="cpu", weights_only=False)
        out = []
        for label, extra in (("frozen encoder", {}), ("LoRA added, before any training", dict(lora_rank=16, lora_alpha=16.0, lora_dropout=0.1))):
            model = build_model(CFG, {**s, **extra}).to(device).eval()
            kept = model.load_trainable(ck["model"], init=bool(extra))
            assert len(kept) == (96 if extra else 0), len(kept)
            new = {}
            for d in predict_photos(model, ds, device, workers=2):
                new.setdefault(d["image_id"], []).append(d)
            n_obj, ious, ds_, counts = 0, [], [], []
            for i in range(len(ds)):
                iid = ds.meta(i)["id"]
                A = [d for d in stored.get(iid, []) if d["score"] >= 0.3]
                B = [d for d in new.get(iid, []) if d["score"] >= 0.25]
                counts.append((len(stored.get(iid, [])), len(new.get(iid, []))))
                n_obj += len(A)
                for c in (1, 2):
                    a, b = [d for d in A if d["category_id"] == c], [d for d in B if d["category_id"] == c]
                    if not a:
                        continue
                    if not b:
                        ious += [0.0] * len(a)
                        continue
                    rl = lambda d: {"size": d["segmentation"]["size"], "counts": d["segmentation"]["counts"].encode() if isinstance(d["segmentation"]["counts"], str) else d["segmentation"]["counts"]}  # noqa: E731
                    m = np.asarray(mu.iou([rl(d) for d in a], [rl(d) for d in b], [0] * len(b)))
                    j = m.argmax(1)
                    ious += m.max(1).tolist()
                    ds_ += [abs(a[q]["score"] - b[j[q]]["score"]) for q in range(len(a)) if m[q, j[q]] >= 0.5]
            ious = np.array(ious)
            assert n_obj > 50 and (ious >= 0.98).mean() > 0.98 and np.max(ds_) < 0.02, (label, n_obj, float((ious >= 0.98).mean()), float(np.max(ds_)))
            out.append(f"{label}: {n_obj} stored predictions with score >= 0.3 on {len(ds)} photos, {float((ious >= 0.98).mean()):.1%} found again with IoU >= 0.98 "
                       f"(lowest IoU {ious.min():.3f}), largest score difference {np.max(ds_):.4f}")
            del model
            torch.cuda.empty_cache()
        return "; ".join(out)
    return go


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0")
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--frozen-run", default=str(Path(CFG["paths"]["runs"]) / "hibou_l" / FROZEN_RUN))
    ap.add_argument("--only", nargs="*", type=int, help="test numbers to run (1-10)")
    a = ap.parse_args()
    device = f"cuda:{a.device}"
    tests = [(1, "LoRA layer", t_lora_layer), (2, "gradients through the stitcher: memory-saving path = ordinary pass", t_gradients),
             (3, "averaged weights file", t_average), (4, "image-set option", t_variant), (5, "run names and older runs' settings", t_names),
             (6, "real Hibou-L with LoRA", t_real_encoder), (10, "a gradient that is not finite skips the step", t_nonfinite_guard)]
    if not a.skip_gpu:
        tests += [(7, "whole model with LoRA (Hibou-B)", t_model_lora(device)), (8, "real Hibou-L model: gradients and memory", t_real_gradients(device)),
                  (9, "the frozen run reproduced, without and with LoRA", t_frozen_run(device, Path(a.frozen_run).resolve()))]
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
