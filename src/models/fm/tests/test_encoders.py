#!/usr/bin/env python
"""Tests of the encoder wrapper (src/models/fm/core/encoders.py) against each checkpoint's official way of running it.

  /path/to/envs/spatial/bin/python src/models/fm/tests/test_encoders.py [--device 0|cpu] [--only NAME ...]

Per encoder:
  1. shapes: 224 px -> (224 / patch)^2 tokens of the configured width, for each requested layer;
  2. official preprocessing + official model = our tokens (normalization applied exactly once, tokens in the right
     order, class / register tokens removed), on a real tissue tile;
  3. other input sizes (448, 896 px): our tokens = the official model's (position embeddings resized by the same rule);
  4. location: changing one patch of the image changes the token at the same (row, column) most;
  5. the stitcher on one aligned tile returns exactly the encoder's tokens.
"official" = Hibou: the repository's own model code and processor; UNI and UNI2-h: timm, as in their model cards; DINOv2 and
Phikon-v2: the Hugging Face model and processor.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
from common import data_cfg, hf_env, load_config  # noqa: E402
from encoders import Encoder, local_snapshot  # noqa: E402
from stitch import Stitcher  # noqa: E402

CFG = load_config()
hf_env(CFG)


def tissue_tile(size):
    """A real RGB tile (uint8, size x size) from a training image with tissue, at 0.5 µm/px."""
    import cv2
    d = data_cfg(CFG)
    root = Path(d["paths"]["derived"]) / d["variants"]["raw"] / "images" / "train"
    img = cv2.imread(str(sorted(root.glob("UTP_*.png"))[0]))[..., ::-1]
    y, x = (img.shape[0] - size) // 2, (img.shape[1] - size) // 2
    return np.ascontiguousarray(img[y:y + size, x:x + size])


def official_tokens(name, e, tile_u8, device):
    """Patch tokens (1 x C x h x w) of the last layer, computed the official way."""
    local = local_snapshot(CFG, e)
    size = tile_u8.shape[0]
    p = e["patch"]
    if e["loader"] == "hf_dinov2":
        from transformers import AutoModel, BitImageProcessor
        pc = json.loads((local / "preprocessor_config.json").read_text())
        proc = BitImageProcessor(do_resize=False, do_center_crop=False, do_rescale=True, rescale_factor=pc["rescale_factor"],
                                 do_normalize=True, image_mean=pc["image_mean"], image_std=pc["image_std"], do_convert_rgb=True)
        pv = proc(images=tile_u8, return_tensors="pt")["pixel_values"].to(device)
        remote = (local / "modeling_dinov2.py").is_file()
        m = AutoModel.from_pretrained(local, trust_remote_code=True) if remote else AutoModel.from_pretrained(local)
        m = m.eval().to(device)
        with torch.no_grad():
            t = m(pixel_values=pv).last_hidden_state[:, 1 + e["registers"]:]
        return t.reshape(1, size // p, size // p, -1).permute(0, 3, 1, 2), ("repository code" if remote else "library class") + ", official processor values"
    import timm
    from torchvision import transforms
    kw = dict(e["timm_kwargs"])
    if "mlp_layer" in kw:                                              # UNI2-h names its layers; the original UNI uses timm's defaults
        kw["mlp_layer"] = getattr(timm.layers, kw["mlp_layer"])
    if "act_layer" in kw:
        kw["act_layer"] = getattr(torch.nn, kw["act_layer"])
    m = timm.create_model(kw.pop("model_name"), pretrained=False, **kw)
    m.load_state_dict(torch.load(local / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
    m = m.eval().to(device)
    pc = json.loads((local / "config.json").read_text())["pretrained_cfg"]          # the repository's own data config
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=pc["mean"], std=pc["std"])])
    pv = tf(tile_u8)[None].to(device)
    with torch.no_grad():
        t = m.forward_features(pv)[:, m.num_prefix_tokens:]
    return t.reshape(1, size // p, size // p, -1).permute(0, 3, 1, 2), "timm forward_features, model-card normalization"


def test_encoder(name, device):
    e = CFG["encoders"][name]
    p = e["patch"]
    out = []
    layers = sorted({max(1, e["depth"] // 4), e["depth"] // 2, 3 * e["depth"] // 4, e["depth"]})
    enc = Encoder(CFG, name, layers=layers).to(device)
    base = 16 * p                                                     # 224 for patch 14, 256 for patch 16: use 224 as official size
    with torch.no_grad():
        x224 = torch.from_numpy(tissue_tile(224)).permute(2, 0, 1)[None].float().div(255).to(device)
        maps = enc(x224)
    ok = len(maps) == len(layers) and all(tuple(m.shape) == (1, e["dim"], 224 // p, 224 // p) for m in maps)
    out.append((f"{name}: shapes at 224 px", ok, f"{[tuple(m.shape) for m in maps]}"))

    for size in (224, 448, 896):
        size = (size // p) * p
        tile = tissue_tile(size)
        off, how = official_tokens(name, e, tile, device)
        with torch.no_grad():
            ours = enc(torch.from_numpy(tile).permute(2, 0, 1)[None].float().div(255).to(device))[-1]
        d = float((ours - off).abs().max())
        scale = float(off.std())
        out.append((f"{name}: {size} px tokens = official ({how})", d < 5e-3 * max(1.0, scale), f"max |difference| {d:.2e}, token SD {scale:.2f}"))

    # location: a changed patch moves its own token most
    size = 16 * p
    tile = tissue_tile(size)
    x = torch.from_numpy(tile).permute(2, 0, 1)[None].float().div(255).to(device)
    hits = []
    with torch.no_grad():
        a = enc(x)[-1]
        for r, c in ((2, 5), (11, 3), (7, 14)):
            y = x.clone()
            y[:, :, r * p:(r + 1) * p, c * p:(c + 1) * p] = 1.0 - y[:, :, r * p:(r + 1) * p, c * p:(c + 1) * p]
            d = (enc(y)[-1] - a).norm(dim=1)[0]
            hits.append(tuple(int(v) for v in np.unravel_index(int(d.argmax()), d.shape)) == (r, c))
    out.append((f"{name}: token (row, column) = image (y // patch, x // patch)", all(hits), f"{sum(hits)}/3 changed patches found at their own token"))

    # stitcher on one aligned tile = the encoder
    st = Stitcher(enc, tile=size, amp=False)
    with torch.no_grad():
        s = st.tokens(x[0])
    d = max(float((s[k] - m[0]).abs().max()) for k, m in enumerate(enc(x)))
    out.append((f"{name}: stitcher on one aligned tile = encoder", d < 1e-4, f"max |difference| {d:.2e}"))
    del enc
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="0")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    device = "cpu" if a.device == "cpu" else f"cuda:{a.device}"
    results = []
    for name in CFG["encoders"]:
        if a.only and name not in a.only:
            continue
        try:
            results += test_encoder(name, device)
        except Exception as ex:  # noqa: BLE001 - report and go on with the next encoder
            import traceback
            results.append((f"{name}: could not be tested", False, traceback.format_exc().strip().split("\n")[-1][:200]))
        if device != "cpu":
            torch.cuda.empty_cache()
    for nm, ok, why in results:
        print(f"{'PASS' if ok else 'FAIL'}  {nm}  {why}", flush=True)
    n_ok = sum(ok for _, ok, _ in results)
    print(f"{n_ok}/{len(results)} tests passed")
    sys.exit(0 if n_ok == len(results) else 1)


if __name__ == "__main__":
    main()
