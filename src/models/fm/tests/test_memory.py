#!/usr/bin/env python
"""Worst-case GPU memory and time of one training step and one prediction, per model (before any long run).

  /path/to/envs/spatial/bin/python src/models/fm/tests/test_memory.py --device 0
        [--models hibou_l:448:maskrcnn hibou_l:448:mask2former ctrl:r50 ctrl:swin_t] [--um-enc 0.5]
        [--um-coarse 1.0] [--lora-rank 16 --enc-chunk 16]        two encoder scales; LoRA fine-tuning of the encoder

Photos tried, each enlarged by the largest training zoom (1.2): the largest training photo, the training photo with the
most objects, and a photo of median size (the typical cost). Prediction uses the largest validation photo with 50 %
tile overlap. A model passes if every step fits into the GPU's memory."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
from common import hf_env, load_config  # noqa: E402
from data import TrainPhotos, WholeImages  # noqa: E402
from engine import build_model  # noqa: E402

CFG = load_config()
hf_env(CFG)


def settings(spec, um_enc, um_coarse=None, lora_rank=0, enc_chunk=16, um_dec=1.0, unfreeze_from=0, adapter="light"):
    p = spec.split(":")
    s = dict(encoder=None, tile=None, head=None, layers=None, um_enc=um_enc, um_coarse=None, no_tokens=False, no_stem=False, m2f_init=None, control=None,
             overlap_eval=0.5, mask_size=28)
    if p[0] == "ctrl":
        s.update(control=p[1], head="maskrcnn" if p[1] == "r50" else "mask2former", m2f_init=None if p[1] == "r50" else f"mask2former_{p[1]}")
    else:
        s.update(encoder=p[0], tile=int(p[1]), head=p[2], um_coarse=um_coarse, m2f_init=(p[3] if len(p) > 3 else "mask2former_swin_l") if p[2] == "mask2former" else None,
                 lora_rank=lora_rank, lora_alpha=float(lora_rank) if lora_rank else None, lora_dropout=0.1 if lora_rank else None, enc_chunk=enc_chunk,
                 um_dec=um_dec, unfreeze_from=unfreeze_from, adapter=adapter)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0")
    ap.add_argument("--models", nargs="+", default=["hibou_l:448:maskrcnn", "hibou_l:448:mask2former", "ctrl:r50", "ctrl:swin_t"])
    ap.add_argument("--um-enc", type=float, default=0.5)
    ap.add_argument("--um-coarse", type=float, help="two encoder scales (foundation-model specs only)")
    ap.add_argument("--lora-rank", type=int, default=0, help="LoRA in the encoder (foundation-model specs only)")
    ap.add_argument("--enc-chunk", type=int, default=16, help="LoRA: encoder tiles per checkpointed segment")
    ap.add_argument("--um-dec", type=float, default=1.0, choices=(1.0, 0.5), help="decoder grid (foundation-model specs with the Mask2Former head)")
    ap.add_argument("--unfreeze-from", type=int, default=0, help="train encoder blocks K .. depth (foundation-model specs only)")
    ap.add_argument("--layer-decay", type=float, default=1.0)
    ap.add_argument("--adapter", default="light", choices=("light", "vit"))
    a = ap.parse_args()
    device = f"cuda:{a.device}"
    ds = TrainPhotos(CFG, seed=0, zoom=(1.2, 1.2), jitter=0.0, he_twice=False, dec_scale=0.5 if a.um_dec == 1.0 else 1.0)
    metas = [ds.base.meta(i) for i in range(len(ds.base))]
    px = np.array([m["height"] * m["width"] for m in metas])
    nobj = np.array([len(ds.base.items[i][1]) for i in range(len(ds.base))])
    picks = {"largest photo": int(px.argmax()), "most objects": int(nobj.argmax()), "median size": int(np.argsort(px)[len(px) // 2])}
    val = WholeImages(CFG, "val")
    vpx = np.array([val.meta(i)["height"] * val.meta(i)["width"] for i in range(len(val))])
    vbig = val[int(vpx.argmax())]
    ok_all = True
    for spec in a.models:
        s = settings(spec, a.um_enc, a.um_coarse, a.lora_rank, a.enc_chunk, a.um_dec, a.unfreeze_from, a.adapter)
        torch.manual_seed(0)
        model = build_model(CFG, s).to(device)
        opt = torch.optim.AdamW(model.param_groups(1e-4, 0.05, layer_decay=a.layer_decay))
        tuned = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and n.startswith("enc."))
        print(f"   trained weights: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f} M, of them in the encoder {tuned / 1e6:.1f} M", flush=True)
        print(f"== {spec}" + (f", two encoder scales" if s.get("um_coarse") else "") + (f", decoder grid {a.um_dec:g} µm/px" if s.get("um_dec", 1.0) != 1.0 else "") + (f", LoRA rank {a.lora_rank}, {a.enc_chunk} tiles per encoder segment" if s.get("lora_rank") else ""),
              flush=True)
        for what, k in picks.items():
            it = ds[k]                                               # epoch 0, position k: zoom 1.2, random flips
            img = it["image"].to(device)
            tg = {kk: v.to(device) for kk, v in it["target"].items()}
            model.train()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                times = []
                for rep in range(2):                                 # the second step is the steady-state time
                    torch.cuda.synchronize(device)
                    t0 = time.time()
                    loss, _ = model(img, tg, generator=torch.Generator().manual_seed(rep))
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize(device)
                    times.append(time.time() - t0)
                tiles = ""
                if model.stitch is not None and not model.stitch.direct:
                    g1 = model.stitch.grid(img.shape[-2], img.shape[-1], 0.0, (16, 16))             # an offset grid: the larger tile count
                    g2 = model.stitch.grid(-(-img.shape[-2] // 2), -(-img.shape[-1] // 2), 0.0, (16, 16)) if model.um_coarse else {"ny": 0, "nx": 0}
                    tiles = f"up to {g1['ny'] * g1['nx'] + g2['ny'] * g2['nx']} encoder tiles, "
                print(f"   train, {what}: {it['uid']} {tuple(img.shape[-2:])} px at zoom 1.2, {tiles}{len(tg['labels'])} objects: "
                      f"{times[-1]:.2f} s per step, peak {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB, loss {float(loss):.2f}", flush=True)
            except torch.cuda.OutOfMemoryError:
                ok_all = False
                print(f"   train, {what}: {it['uid']} {tuple(img.shape[-2:])} px: OUT OF MEMORY", flush=True)
                opt.zero_grad(set_to_none=True)
            del img, tg
            torch.cuda.empty_cache()
        model.eval()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            torch.cuda.synchronize(device)
            t0 = time.time()
            dets = model.predict(vbig["image"].to(device))
            torch.cuda.synchronize(device)
            print(f"   predict, largest validation photo {vbig['uid']} {tuple(vbig['image'].shape[-2:])} px: {time.time() - t0:.2f} s, "
                  f"peak {torch.cuda.max_memory_allocated(device) / 1e9:.1f} GB, {len(dets)} instances", flush=True)
        except torch.cuda.OutOfMemoryError:
            ok_all = False
            print("   predict, largest validation photo: OUT OF MEMORY", flush=True)
        del model, opt
        torch.cuda.empty_cache()
    print("PASS" if ok_all else "FAIL: at least one step did not fit")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
