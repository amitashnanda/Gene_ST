"""Encoders: a pretrained ViT used as a patch-token extractor (frozen by default).

    enc = Encoder(cfg, "hibou_l", layers=[6, 12, 18, 24])
    maps = enc(x)        # x: B x 3 x H x W, RGB in [0, 1], H and W multiples of enc.patch
                         # maps: one B x C x H/patch x W/patch tensor per requested layer (after the final layer norm)
    enc = Encoder(cfg, "hibou_l", layers=[6, 12, 18, 24], lora=dict(rank=16, alpha=16, dropout=0.1))
                         # fine-tuning with LoRA: the pretrained weights stay frozen; small trained matrices are added to
                         # the query and value projections of every block
    enc = Encoder(cfg, "hibou_l", layers=[6, 12, 18, 24], unfreeze_from=1)
                         # normal fine-tuning: the weights of blocks unfreeze_from .. depth are trained (1 = every block);
                         # embeddings, class / register tokens and the final norm stay frozen

Rules that hold for every encoder:
* the checkpoint's own input normalization (config `mean` / `std`) is applied here, exactly once; no resize, no crop;
* class and register tokens are removed; token (row, column) = image (y // patch, x // patch);
* weights are loaded from the pinned local snapshot of the Hugging Face cache (never from the network);
* inputs other than 224 px use resized position embeddings: `pos_interp: dino_offset` reproduces the rule of the
  checkpoint repository's own model code (Hibou), `native` the library's rule.
"""
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def local_snapshot(cfg, e):
    """Folder of the pinned files in the local Hugging Face cache (error if they were not downloaded: download_weights.py)."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(e["repo"], revision=e["revision"], allow_patterns=list(e["files"]), local_files_only=True,
                                  cache_dir=str(Path(cfg["paths"]["hf_home"]) / "hub")))


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trained low-rank update (LoRA, arXiv 2106.09685):

        y = W x + b + (alpha / rank) * B A dropout(x)        A: rank x in (random start), B: out x rank (zero start)

    B starts at zero, so at the start the layer computes exactly what the frozen layer computes. Dropout acts on the
    input of the update only, and only while the model trains (`drop`, set by Encoder.lora_dropout)."""

    def __init__(self, base, rank, alpha, dropout=0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRA needs a linear layer, got {type(base).__name__}")
        self.base = base
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale, self.p, self.drop = float(alpha) / rank, float(dropout), False

    def forward(self, x):
        z = F.dropout(x, self.p, True) if self.drop and self.p else x
        return self.base(x) + F.linear(F.linear(z, self.lora_A), self.lora_B) * self.scale

    def delta(self):
        """The update of the frozen weight matrix (out x in) that the two small matrices stand for."""
        return (self.lora_B @ self.lora_A) * self.scale


def dino_offset_rule(emb):
    """Position-embedding resizing as in the checkpoint repository's code (DINO: scale factor with the +0.1 offset,
    bicubic, no antialiasing), bound to a Hugging Face DINOv2 embeddings module."""

    def interpolate_pos_encoding(embeddings, height, width):
        num_patches = embeddings.shape[1] - 1
        num_positions = emb.position_embeddings.shape[1] - 1
        if num_patches == num_positions and height == width:
            return emb.position_embeddings
        class_pos_embed = emb.position_embeddings[:, 0]
        patch_pos_embed = emb.position_embeddings[:, 1:]
        dim = embeddings.shape[-1]
        h = height // emb.config.patch_size + 0.1
        w = width // emb.config.patch_size + 0.1
        n = int(math.sqrt(num_positions))
        patch_pos_embed = patch_pos_embed.reshape(1, n, n, dim).permute(0, 3, 1, 2)
        target_dtype = patch_pos_embed.dtype
        patch_pos_embed = F.interpolate(patch_pos_embed.to(dtype=torch.float32),
                                        scale_factor=(float(h / math.sqrt(num_positions)), float(w / math.sqrt(num_positions))),
                                        mode="bicubic", align_corners=False).to(dtype=target_dtype)
        if int(h) != patch_pos_embed.shape[-2] or int(w) != patch_pos_embed.shape[-1]:
            raise ValueError("width or height does not match the interpolated position embeddings")
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos_embed.unsqueeze(0), patch_pos_embed), dim=1)

    return interpolate_pos_encoding


class Encoder(nn.Module):
    def __init__(self, cfg, name, layers=None, lora=None, unfreeze_from=None):
        """lora: None (frozen encoder) or dict(rank, alpha, dropout[, targets]): see add_lora.
        unfreeze_from: None / 0 (frozen encoder) or the first block (1-based) whose weights are trained: see unfreeze."""
        super().__init__()
        e = cfg["encoders"][name]
        self.name, self.patch, self.dim, self.depth, self.registers = name, int(e["patch"]), int(e["dim"]), int(e["depth"]), int(e["registers"])
        self.layers = [int(x) for x in (layers or [self.depth])]          # block numbers: 1 = first block, depth = last
        if any(not 1 <= x <= self.depth for x in self.layers):
            raise ValueError(f"{name}: layers {self.layers} outside 1..{self.depth}")
        self.register_buffer("mean", torch.tensor(e["mean"], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(e["std"], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        local = local_snapshot(cfg, e)
        self.kind = e["loader"]
        if self.kind == "hf_dinov2":
            from transformers import Dinov2Model, Dinov2WithRegistersConfig, Dinov2WithRegistersModel
            if self.registers:
                c = Dinov2WithRegistersConfig.from_pretrained(local)
                m, info = Dinov2WithRegistersModel.from_pretrained(local, config=c, attn_implementation="sdpa", output_loading_info=True)
            else:
                m, info = Dinov2Model.from_pretrained(local, attn_implementation="sdpa", output_loading_info=True)
            if info["missing_keys"] or info["unexpected_keys"] or info["mismatched_keys"]:
                raise RuntimeError(f"{name}: weights do not fit the model class: {info}")
            c = m.config
            got = (c.patch_size, c.hidden_size, c.num_hidden_layers, getattr(c, "num_register_tokens", 0))
            if got != (self.patch, self.dim, self.depth, self.registers):
                raise RuntimeError(f"{name}: checkpoint (patch, dim, depth, registers) = {got}, config.yaml says "
                                   f"{(self.patch, self.dim, self.depth, self.registers)}")
            if e.get("pos_interp", "native") == "dino_offset":
                m.embeddings.interpolate_pos_encoding = dino_offset_rule(m.embeddings)
        elif self.kind == "timm":
            import timm
            kw = dict(e["timm_kwargs"])
            kw["mlp_layer"] = getattr(timm.layers, kw["mlp_layer"]) if "mlp_layer" in kw else None
            kw["act_layer"] = getattr(torch.nn, kw["act_layer"]) if "act_layer" in kw else None
            kw = {k: v for k, v in kw.items() if v is not None}
            m = timm.create_model(kw.pop("model_name"), pretrained=False, **kw)
            m.load_state_dict(torch.load(local / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
            got = (m.patch_embed.patch_size[0], m.embed_dim, len(m.blocks), m.num_reg_tokens)
            if got != (self.patch, self.dim, self.depth, self.registers):
                raise RuntimeError(f"{name}: checkpoint (patch, dim, depth, registers) = {got}, config.yaml differs")
        else:
            raise ValueError(f"{name}: unknown loader {self.kind}")
        self.model = m.eval()
        self.model.requires_grad_(False)
        self.source = str(local)
        self.lora = None
        self.tuned = None
        if lora and lora.get("rank"):
            self.add_lora(**lora)
        if unfreeze_from:
            self.unfreeze(int(unfreeze_from))

    def add_lora(self, rank, alpha=None, dropout=0.0, targets=("query", "value")):
        """LoRA on the `targets` projections of the self-attention of EVERY block. The pretrained weights stay frozen
        and are never saved; only the new matrices are trained (Hibou-L, rank 16, query + value: 1,572,864 weights)."""
        if self.kind != "hf_dinov2":
            raise NotImplementedError(f"{self.name}: LoRA is implemented for the Hugging Face DINOv2 classes (Hibou, DINOv2, Phikon-v2)")
        if self.lora:
            raise RuntimeError(f"{self.name}: LoRA was already added")
        n = 0
        for blk in self.model.encoder.layer:
            att = blk.attention.attention
            for t in targets:
                setattr(att, t, LoRALinear(getattr(att, t), int(rank), float(alpha or rank), float(dropout or 0.0)))
                n += 1
        self.lora = dict(rank=int(rank), alpha=float(alpha or rank), dropout=float(dropout or 0.0), targets=list(targets), layers=n,
                         weights=sum(p.numel() for p in self.parameters() if p.requires_grad))

    def blocks(self):
        """The transformer blocks, first to last."""
        return list(self.model.encoder.layer if self.kind == "hf_dinov2" else self.model.blocks)

    def unfreeze(self, first):
        """Normal fine-tuning: the weights of blocks first .. depth (1-based; 1 = every block) are trained. Everything
        else in the encoder stays frozen: patch and position embeddings, class and register tokens, the final norm
        (which is applied to every token map, also those of frozen blocks). The encoder stays in eval mode."""
        if self.lora:
            raise RuntimeError(f"{self.name}: LoRA and unfrozen blocks are two ways to train the encoder; use one")
        if self.tuned:
            raise RuntimeError(f"{self.name}: blocks were already unfrozen")
        if not 1 <= first <= self.depth:
            raise ValueError(f"{self.name}: unfreeze_from {first} outside 1..{self.depth}")
        bl = self.blocks()
        if len(bl) != self.depth:
            raise RuntimeError(f"{self.name}: {len(bl)} blocks found, {self.depth} expected")
        for b in bl[first - 1:]:
            b.requires_grad_(True)
        self.tuned = dict(first=first, blocks=self.depth - first + 1, weights=sum(p.numel() for p in self.parameters() if p.requires_grad))

    def block_of(self, name):
        """1-based block number of one of this module's parameter names ('model.encoder.layer.7.x' -> 8), else None."""
        key = "model.encoder.layer." if self.kind == "hf_dinov2" else "model.blocks."
        if not name.startswith(key):
            return None
        return int(name[len(key):].split(".", 1)[0]) + 1

    def lora_layers(self):
        return [m for m in self.modules() if isinstance(m, LoRALinear)]

    def lora_dropout(self, on):
        """Dropout inside the LoRA updates on / off (on only while the model trains; the encoder itself stays in eval mode)."""
        for m in self.lora_layers():
            m.drop = bool(on)

    def train(self, mode=True):                      # the pretrained encoder never leaves eval mode
        return super().train(False)

    def normalize(self, x):
        return (x - self.mean) / self.std

    def forward(self, x):
        """x: B x 3 x H x W, RGB in [0, 1]. -> list of B x C x H/patch x W/patch, one per layer of self.layers."""
        b, ch, h, w = x.shape
        p = self.patch
        if ch != 3 or h % p or w % p:
            raise ValueError(f"{self.name}: input {tuple(x.shape)} must be B x 3 x H x W with H and W multiples of {p}")
        x = self.normalize(x)
        if self.kind == "hf_dinov2":
            hs = self.model(pixel_values=x, output_hidden_states=True).hidden_states      # [embeddings, block 1, ..., block depth]
            out = []
            for k in self.layers:
                t = self.model.layernorm(hs[k])[:, 1 + self.registers:]                    # drop class and register tokens
                out.append(t.reshape(b, h // p, w // p, self.dim).permute(0, 3, 1, 2))
            return out
        return list(self.model.forward_intermediates(x, indices=[k - 1 for k in self.layers], norm=True, output_fmt="NCHW",
                                                     intermediates_only=True))
