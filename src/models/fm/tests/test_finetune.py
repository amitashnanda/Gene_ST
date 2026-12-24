#!/usr/bin/env python
"""Tests of normal fine-tuning of the encoder (unfrozen blocks, layer-wise learning-rate decay) and of the decoder grid
at 0.5 µm/px.

  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/tests/test_finetune.py                  all tests on the CPU (a few minutes)
  $PY src/models/fm/tests/test_finetune.py --device 0       the whole-model tests on a GPU (faster)
        [--only 1 4]                                  some tests only

 1. encoder: exactly the blocks asked for become trainable (both loaders), embeddings and the final norm stay frozen,
    the tokens are those of the frozen encoder, LoRA and unfrozen blocks exclude each other;
 2. gradients through the tile stitcher with real unfrozen weights: the memory-saving path (tiles in checkpointed
    segments) gives the gradients of an ordinary pass, for both encoder inputs;
 3. optimizer groups: without layer decay as before; with it one group per block at enc_lr x d ** (depth - k); every
    trained weight in exactly one group; biases, norms and layer scales without weight decay;
 4. whole model (Hibou-B, two encoder scales, Mask2Former), one step: finite gradients in every unfrozen block, also
    from each encoder scale alone, none in frozen weights; only trained weights change; checkpoint round trip; start
    from weights of a frozen model; with untouched blocks the predictions equal the frozen model's;
 5. run names and the settings of runs made before these options existed;
 6. the averaged-weights file: trained encoder weights are averaged like every other weight;
 7. decoder grid at 0.5 µm/px: targets on the photo's own grid, a finite loss, predictions inside the photo.
"""
import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
from common import hf_env, load_config  # noqa: E402
from data import TrainPhotos, instance_targets  # noqa: E402
from encoders import Encoder  # noqa: E402
from engine import build_model, model_name  # noqa: E402
from model import InstanceModel  # noqa: E402
from stitch import Stitcher  # noqa: E402

CFG = load_config()
hf_env(CFG)
KW = dict(encoder="hibou_b", tile=448, head="mask2former", m2f_init="mask2former_swin_t", um_coarse=1.0)


def run(name, fn, results):
    try:
        info = fn()
        results.append((name, True, info or ""))
    except Exception as e:  # noqa: BLE001
        import traceback
        results.append((name, False, traceback.format_exc().strip().split("\n")[-1][:300]))


def small_photo(device):
    """The smallest of 40 training photos with at least 3 objects (un-augmented), on `device`."""
    ds = TrainPhotos(CFG, seed=0, limit=40, augment=False, he_twice=False)
    px = [ds.base.meta(i)["height"] * ds.base.meta(i)["width"] if len(ds.base.items[i][1]) >= 3 else 10 ** 12 for i in range(len(ds.base))]
    it = ds[int(np.argmin(px))]
    return it["uid"], it["image"].to(device), {k: v.to(device) for k, v in it["target"].items()}


def t_encoder():
    frozen = Encoder(CFG, "hibou_b", layers=[3, 6, 9, 12])
    enc = Encoder(CFG, "hibou_b", layers=[3, 6, 9, 12], unfreeze_from=10)
    names = [n for n, p in enc.named_parameters() if p.requires_grad]
    blocks = sorted({enc.block_of(n) for n in names})
    assert blocks == [10, 11, 12] and all(enc.block_of(n) is not None for n in names), blocks
    assert enc.tuned["first"] == 10 and enc.tuned["blocks"] == 3 and enc.tuned["weights"] == sum(p.numel() for p in enc.parameters() if p.requires_grad)
    not_trained = [n for n, p in enc.named_parameters() if not p.requires_grad]
    assert any("embeddings" in n for n in not_trained) and any(n.startswith("model.layernorm") for n in not_trained), "embeddings and the final norm must stay frozen"
    assert not enc.model.training, "the pretrained model stays in eval mode"
    x = torch.rand(2, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        d = max(float((a - b).abs().max()) for a, b in zip(enc(x), frozen(x)))
    assert d == 0.0, d
    for bad in (0.5, 13):
        try:
            Encoder(CFG, "hibou_b", unfreeze_from=bad) if bad == 13 else enc.unfreeze(5)
            raise AssertionError("an impossible request must be refused")
        except (ValueError, RuntimeError):
            pass
    try:
        Encoder(CFG, "hibou_b", lora=dict(rank=4), unfreeze_from=10)
        raise AssertionError("LoRA together with unfrozen blocks must be refused")
    except RuntimeError:
        pass
    info = f"Hibou-B: blocks 10 to 12 trainable ({enc.tuned['weights'] / 1e6:.1f} M weights), tokens identical to the frozen encoder's"
    if "uni" in CFG["encoders"]:                                           # the timm loader (UNI)
        u = Encoder(CFG, "uni", layers=[6, 12, 18, 24], unfreeze_from=23)
        ub = sorted({u.block_of(n) for n, p in u.named_parameters() if p.requires_grad})
        assert ub == [23, 24] and len(u.blocks()) == 24, ub
        assert all(not p.requires_grad for n, p in u.named_parameters() if u.block_of(n) is None)
        info += f"; UNI (timm): blocks 23 and 24 trainable ({u.tuned['weights'] / 1e6:.1f} M weights)"
    return info


def t_gradients():
    torch.manual_seed(0)
    enc = Encoder(CFG, "hibou_b", layers=[3, 6, 9, 12], unfreeze_from=7)
    params = [p for p in enc.parameters() if p.requires_grad]
    st = Stitcher(enc, tile=224, tile_batch=8, amp=False)
    img = torch.rand(3, 448, 672)
    coarse = F.avg_pool2d(img[None], 2)[0]
    loss_of = lambda maps: sum((m.float() ** 2).mean() for m in maps)  # noqa: E731
    out = []
    for chunk in (1, 4):
        for p in params:
            p.grad = None
        (loss_of(st.tokens(img, overlap=0.0, phase=(3, 5), grad_chunk=chunk)) + loss_of(st.tokens(coarse, overlap=0.0, phase=(1, 2), grad_chunk=chunk))).backward()
        g_chunk = [p.grad.clone() for p in params]
        for p in params:
            p.grad = None
        with torch.enable_grad():
            g1, g2 = st.grid(448, 672, 0.0, (3, 5)), st.grid(coarse.shape[-2], coarse.shape[-1], 0.0, (1, 2))
            a = [st.fold(tk, g1, 0.0) for tk in enc(st.tiles(img, g1))]
            b = [st.fold(tk, g2, 0.0) for tk in enc(st.tiles(coarse, g2))]
            (loss_of(a) + loss_of(b)).backward()
        diff = max(float((x - p.grad).abs().max()) for x, p in zip(g_chunk, params))
        scale = max(float(p.grad.abs().max()) for p in params)
        assert diff <= 1e-5 * scale + 1e-9 and all(float(x.abs().sum()) > 0 for x in g_chunk), (chunk, diff, scale)
        out.append(f"{chunk} tile(s) per segment: largest difference {diff:.1e} (largest gradient {scale:.1e})")
    assert all(p.grad is None for n, p in enc.named_parameters() if not p.requires_grad)
    return "; ".join(out)


def t_groups():
    model = InstanceModel(CFG, unfreeze_from=1, **KW)
    trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
    g1 = model.param_groups(1e-5, 0.05, 0.1, enc_lr=2e-5)
    assert [g["name"] for g in g1] == ["new", "new_nodecay", "encoder", "encoder_nodecay"], [g["name"] for g in g1]
    assert [g["lr"] for g in g1] == [1e-5, 1e-5, 2e-5, 2e-5] and [g["weight_decay"] for g in g1] == [0.05, 0.0, 0.05, 0.0]
    g2 = model.param_groups(1e-5, 0.05, 0.1, enc_lr=2e-5, layer_decay=0.9)
    names = [g["name"] for g in g2]
    assert names[:2] == ["new", "new_nodecay"] and len(names) == 2 + 2 * 12, names
    for g in g2[2:]:
        k = int(g["name"].split("_b")[1][:2])
        assert abs(g["lr"] - 2e-5 * 0.9 ** (12 - k)) < 1e-18 and g["weight_decay"] == (0.0 if g["name"].endswith("_nodecay") else 0.05), g["name"]
        want = {id(p) for n, p in model.enc.named_parameters() if p.requires_grad and model.enc.block_of(n) == k and (p.ndim <= 1) == g["name"].endswith("_nodecay")}
        assert {id(p) for p in g["params"]} == want, g["name"]
    for gs in (g1, g2):
        ids = [id(p) for g in gs for p in g["params"]]
        assert len(ids) == len(set(ids)) == len(trained), "every trained weight must be in exactly one optimizer group"
    scales = [n for n, p in model.enc.named_parameters() if p.requires_grad and "layer_scale" in n]
    nodecay = {id(p) for g in g2 if g["name"].endswith("_nodecay") for p in g["params"]}
    assert scales and all(id(dict(model.enc.named_parameters())[n]) in nodecay for n in scales), "layer scales must not get weight decay"
    fz = InstanceModel(CFG, **KW)
    assert [g["name"] for g in fz.param_groups(1e-4, 0.05)] == ["new", "new_nodecay"] and fz.grad_chunk is None and model.grad_chunk == 16
    lo, hi = min(g["lr"] for g in g2[2:]), max(g["lr"] for g in g2[2:])
    return f"without layer decay: new, new_nodecay, encoder, encoder_nodecay; with 0.9: 24 block groups, {lo:.2e} (block 1) to {hi:.2e} (block 12); frozen model: groups as before"


def t_model(device):
    def go():
        torch.manual_seed(0)
        uid, img, tgt = small_photo(device)
        model = InstanceModel(CFG, unfreeze_from=7, enc_chunk=4, **KW).to(device)
        frozen_w = {n: p.detach().clone() for n, p in model.enc.named_parameters() if not p.requires_grad}
        trained = {n: p for n, p in model.named_parameters() if p.requires_grad}
        enc_tr = [n for n in trained if n.startswith("enc.")]
        assert sorted({model.enc.block_of(n[4:]) for n in enc_tr}) == list(range(7, 13))
        before = {n: p.detach().clone() for n, p in trained.items()}
        # with untouched blocks the model predicts what the frozen model with the same adapter and head predicts
        fz = InstanceModel(CFG, **KW).to(device).eval()
        kept = model.load_trainable(fz.trainable_state(), init=True)
        assert sorted(kept) == sorted(enc_tr), "a start from a frozen model's weights must leave exactly the encoder blocks as built"
        model.eval()
        r1, r3 = model.predict_raw(img), fz.predict_raw(img)
        d = float(np.abs(r1["scores"] - r3["scores"]).max())
        assert d < 1e-4 and np.array_equal(r1["labels"], r3["labels"]), d
        del fz
        opt = torch.optim.AdamW(model.param_groups(1e-5, 0.05, 0.1, enc_lr=1e-5, layer_decay=0.9))
        model.train()
        assert not model.enc.training and not model.enc.model.training
        total, parts = model(img, tgt, generator=torch.Generator().manual_seed(0))
        assert torch.isfinite(total), parts
        total.backward()
        g = {n: float(trained[n].grad.abs().sum()) for n in enc_tr}
        per_block = {k: sum(v for n, v in g.items() if model.enc.block_of(n[4:]) == k) for k in range(7, 13)}
        assert np.isfinite(list(g.values())).all() and min(per_block.values()) > 0, per_block
        assert all(p.grad is None for n, p in model.enc.named_parameters() if not p.requires_grad)
        assert sum(float(p.grad.abs().sum()) for p in model.adapter.parameters()) > 0
        opt.step()
        opt.zero_grad(set_to_none=True)
        assert all(torch.equal(p, frozen_w[n]) for n, p in model.enc.named_parameters() if not p.requires_grad), "a frozen weight changed"
        moved = sum(not torch.equal(p, before[n]) for n, p in trained.items() if n.startswith("enc.") and p.ndim > 1)
        assert moved == sum(p.ndim > 1 for n, p in trained.items() if n.startswith("enc.")), "every trained weight matrix of the encoder must have moved"
        eimg, dimg, (hd, wd) = model.grids(model.to_float(img))
        for x in (eimg, dimg[0, :, :hd, :wd]):                                         # each encoder scale alone
            sum(t.float().pow(2).mean() for t in model.encode(x, True, torch.Generator().manual_seed(2))).backward()
            gb = [sum(float(trained[n].grad.abs().sum()) for n in enc_tr if model.enc.block_of(n[4:]) == k) for k in range(7, 13)]
            assert np.isfinite(gb).all() and min(gb) > 0, gb
            model.zero_grad(set_to_none=True)
        st = {k: v.clone() for k, v in model.trainable_state().items()}
        assert set(st) == set(trained)
        other = InstanceModel(CFG, unfreeze_from=7, enc_chunk=4, **KW).to(device)
        other.load_trainable(st)
        assert all(torch.equal(p, st[n]) for n, p in other.named_parameters() if p.requires_grad)
        try:
            other.load_trainable({k: v for k, v in st.items() if not k.startswith("enc.")})
            raise AssertionError("weights without the trained encoder blocks must be refused outside a start from another run")
        except RuntimeError:
            pass
        other.eval(), model.eval()
        a, b = model.predict_raw(img), other.predict_raw(img)
        assert np.array_equal(a["scores"], b["scores"]) and np.array_equal(a["logits"], b["logits"]), "a reloaded model must predict the same"
        return (f"{uid} {tuple(img.shape[-2:])} px: blocks 7 to 12 of Hibou-B trained, loss {float(total):.3f}; untouched blocks: scores equal the frozen "
                f"model's (largest difference {d:.1e}); gradients in every trained block, also from each encoder scale alone; frozen weights unchanged; "
                f"{len(st)} tensors saved and reloaded with identical predictions")
    return go


def t_names():
    T = importlib.import_module("train")
    s = dict(encoder="hibou_l", tile=448, head="mask2former", um_enc=0.5, um_coarse=1.0, no_tokens=False, no_stem=False, control=None, mask_size=28, variant="raw")
    assert model_name(s) == "hibou_l_t448_um0.5+1_mask2former"
    assert model_name({**s, "unfreeze_from": 1}) == "hibou_l_t448_um0.5+1_mask2former_ft1"
    assert model_name({**s, "unfreeze_from": 13, "variant": "reinhard_stain"}) == "hibou_l_t448_um0.5+1_mask2former_ft13_reinhard_stain"
    assert model_name({**s, "um_dec": 0.5}) == "hibou_l_t448_um0.5+1_dec0.5_mask2former" and model_name({**s, "um_dec": 1.0}) == model_name(s)
    assert model_name({**s, "lora_rank": 16}) == "hibou_l_t448_um0.5+1_mask2former_lora16"
    assert T.OLDER_RUNS["unfreeze_from"] == 0 and T.OLDER_RUNS["layer_decay"] == 1.0 and T.OLDER_RUNS["um_dec"] == 1.0
    old = {**s, "layers": None, "m2f_init": "mask2former_swin_t", "overlap_eval": 0.5, "encoder": "hibou_b"}       # a run from before the options
    m = build_model(CFG, old)
    assert m.um_dec == 1.0 and m.enc.tuned is None and m.enc.lora is None and m.grad_chunk is None
    return "names: _ft<k> for trained blocks, _dec0.5 for the fine decoder grid, none for the defaults; settings of earlier runs build the model they had"


def t_average():
    avg = importlib.import_module("average_checkpoints")
    g = torch.Generator().manual_seed(0)
    a = {"enc.model.encoder.layer.11.mlp.fc1.weight": torch.randn(4, 3, generator=g), "adapter.x": torch.randn(5, generator=g)}
    b = {k: torch.randn(v.shape, generator=g) for k, v in a.items()}
    mean, n = avg.average_states(iter([a, b]))
    assert n == 2 and all(torch.allclose(mean[k], (a[k].double() + b[k].double()).div(2).float()) for k in a) and all(mean[k].shape == a[k].shape for k in a)
    return "trained encoder weights are averaged like the adapter's and the head's"


def t_um_dec(device):
    def go():
        torch.manual_seed(0)
        ds = TrainPhotos(CFG, seed=0, limit=40, augment=False, he_twice=False, dec_scale=1.0)
        px = [ds.base.meta(i)["height"] * ds.base.meta(i)["width"] if len(ds.base.items[i][1]) >= 3 else 10 ** 12 for i in range(len(ds.base))]
        k = int(np.argmin(px))
        it = ds[k]
        img = it["image"].to(device)
        tgt = {kk: v.to(device) for kk, v in it["target"].items()}
        h, w = img.shape[-2:]
        assert tuple(tgt["masks"].shape[-2:]) == (h, w), "targets of a 0.5 µm/px decoder grid lie on the photo's own grid"
        half = instance_targets(ds.base[k]["polys"], h, w)
        assert tuple(half["masks"].shape[-2:]) == (-(-h // 2), -(-w // 2)) and len(half["labels"]) == len(tgt["labels"])
        a2 = np.array([float(m.sum()) for m in tgt["masks"].cpu()]) / 4.0
        a1 = np.array([float(m.sum()) for m in half["masks"]])
        assert np.abs(a2 - a1).max() <= 0.05 * a1.max() + 8, "the same objects on both grids (areas in 1.0 µm/px cells)"
        model = InstanceModel(CFG, um_dec=0.5, **KW).to(device)
        eimg, dimg, (hd, wd) = model.grids(model.to_float(img))
        assert (hd, wd) == (h, w) and dimg.shape[-2] % 32 == 0 and dimg.shape[-1] % 32 == 0 and eimg.shape[-2:] == img.shape[-2:]
        assert model.adapter.token_stride == 14 and model.adapter.coarse_stride == 28, (model.adapter.token_stride, model.adapter.coarse_stride)
        model.train()
        total, parts = model(img, tgt, generator=torch.Generator().manual_seed(0))
        assert torch.isfinite(total), parts
        total.backward()
        model.eval()
        raw = model.predict_raw(img)
        assert raw["up"] == 4 and raw["logits"].shape[-2] == dimg.shape[-2] // 4
        dets = model.finish(raw, 0.0)
        assert dets and all(d["x1"] >= 0 and d["y1"] >= 0 and d["x1"] + d["mask"].shape[1] <= w and d["y1"] + d["mask"].shape[0] <= h for d in dets)
        for bad in (dict(head="maskrcnn"), dict(um_enc=1.0, um_coarse=None)):
            try:
                InstanceModel(CFG, **{**KW, **bad, "um_dec": 0.5})
                raise AssertionError("a 0.5 µm/px decoder grid with this model must be refused")
            except ValueError:
                pass
        return (f"{it['uid']} {h} x {w} px: targets {tuple(tgt['masks'].shape)} on the photo's grid, object areas agree with the 1.0 µm/px targets; "
                f"token strides 14 and 28 decoder pixels; loss {float(total):.3f}; {len(dets)} raw predictions, all inside the photo; mask cells of 4 photo pixels")
    return go


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", help="cpu, or a GPU id for the whole-model tests")
    ap.add_argument("--only", nargs="*", type=int)
    a = ap.parse_args()
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    tests = [(1, "encoder: unfrozen blocks", t_encoder), (2, "gradients through the stitcher with unfrozen weights", t_gradients), (3, "optimizer groups and layer decay", t_groups),
             (4, "whole model with unfrozen blocks (Hibou-B)", t_model(device)), (5, "run names and older runs' settings", t_names), (6, "averaged weights file", t_average),
             (7, "decoder grid at 0.5 µm/px", t_um_dec(device))]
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
