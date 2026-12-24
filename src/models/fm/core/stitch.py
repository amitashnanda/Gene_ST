"""Token stitching: the encoder computes tokens on tiles; the tokens are put back into ONE map that
covers the whole image. Tiles exist only to compute tokens: the instance head later sees the whole map, so no crypt or
gland is cut by a tile border.

    st = Stitcher(encoder, tile=448)
    maps = st.tokens(img, overlap=0.0, phase="random")      # training: no overlap, a new grid offset every call
    maps = st.tokens(img, overlap=0.5)                       # inference: 50 % overlap, blended
    # img: 3 x H x W, RGB in [0, 1]; maps: one C x ceil(H / patch) x ceil(W / patch) tensor per encoder layer

Geometry, in tokens (one token = patch x patch pixels):
* the image is padded at the bottom / right to a multiple of the patch size (reflection);
* the tile grid has tiles of t = tile / patch tokens and a step of s = t (no overlap) or t / 2 (50 % overlap); `phase`
  (py, px), 0 <= p < s, shifts the grid up / left, so that tile borders fall on different tissue at every call;
* the image is reflection-padded so that every tile is complete; tokens of padded area are dropped at the end;
* overlapping tokens are averaged with a weight that is high in the middle of a tile and low at its border;
* `template` (one C x t x t tensor per layer, from position_template()) is subtracted from every tile first: it removes
  the part of a token that only depends on its position inside the tile.

Gradients (an encoder with trained weights, LoRA): `tokens(..., grad_chunk=n)` keeps the path from the token maps back
to the encoder's trained weights. A photo has up to about 200 tiles and the activations of 24 blocks for all of them do
not fit into a GPU, so the tiles go through the encoder n at a time, each chunk as a checkpointed segment
(torch.utils.checkpoint, non-reentrant): the forward pass stores no activations; the backward pass computes one chunk
again, takes its gradients and frees it before the next. The gradients are those of one ordinary pass (the random
numbers of dropout are restored for the second computation; tests/test_lora.py), the memory is that of one chunk.
"""
import math

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def reflect_pad(x, left, right, top, bottom):
    """Reflection padding of a B x C x H x W tensor by any amount (torch's own mode needs pad < size)."""
    while left or right or top or bottom:
        h, w = x.shape[-2:]
        l, r, t, b = min(left, w - 1), min(right, w - 1), min(top, h - 1), min(bottom, h - 1)
        if (l, r, t, b) == (0, 0, 0, 0):                      # 1-pixel sides cannot be reflected: repeat them
            x = F.pad(x, (left, right, top, bottom), mode="replicate")
            break
        x = F.pad(x, (l, r, t, b), mode="reflect")
        left, right, top, bottom = left - l, right - r, top - t, bottom - b
    return x


def window(t, overlap, device=None):
    """Blending weights of one tile (t x t): 1 everywhere without overlap; a tent (never zero) with overlap."""
    if not overlap:
        return torch.ones(t, t, device=device)
    i = torch.arange(t, device=device, dtype=torch.float32)
    w = torch.minimum(i + 1, t - i) / math.ceil(t / 2)
    return w[:, None] * w[None, :]


def n_tiles(n, t, s, phase):
    """Number of tiles of t tokens, step s, first tile starting at -phase, needed to cover n tokens."""
    return max(1, math.ceil((n + phase - t) / s) + 1)


class Stitcher:
    def __init__(self, encoder, tile=448, tile_batch=64, amp=True):
        """tile: tile side in pixels, or None / 0 = direct mode: the whole image goes through the encoder in one pass
        (padded to a multiple of the patch size; no tiles, no offsets, no template)."""
        self.enc = encoder
        self.p = encoder.patch
        self.direct = not tile
        if not self.direct and tile % self.p:
            raise ValueError(f"tile {tile} is not a multiple of the patch size {self.p}")
        self.tile, self.t, self.tile_batch, self.amp = tile, (tile // self.p if tile else None), tile_batch, amp

    def grid(self, h, w, overlap=0.0, phase=None, generator=None):
        """Tile grid of an h x w pixel image -> dict (all in tokens unless named _px)."""
        p, t = self.p, self.t
        s = t if not overlap else max(1, int(round(t * (1 - overlap))))
        hp, wp = math.ceil(h / p), math.ceil(w / p)
        if phase is None:
            py = px = 0
        elif isinstance(phase, str) and phase == "random":
            py, px = (int(torch.randint(0, s, (1,), generator=generator)) for _ in range(2))
        else:
            py, px = int(phase[0]) % s, int(phase[1]) % s
        ny, nx = n_tiles(hp, t, s, py), n_tiles(wp, t, s, px)
        return dict(hp=hp, wp=wp, s=s, py=py, px=px, ny=ny, nx=nx, Hc=(ny - 1) * s + t, Wc=(nx - 1) * s + t)

    def tiles(self, img, g):
        """3 x H x W image -> (ny * nx) x 3 x tile x tile tensor of the grid g (row-major)."""
        p, t = self.p, self.t
        h, w = img.shape[-2:]
        x = reflect_pad(img[None], g["px"] * p, g["Wc"] * p - g["px"] * p - w, g["py"] * p, g["Hc"] * p - g["py"] * p - h)
        x = x.unfold(2, t * p, g["s"] * p).unfold(3, t * p, g["s"] * p)           # 1 x 3 x ny x nx x T x T
        return x.permute(0, 2, 3, 1, 4, 5).reshape(g["ny"] * g["nx"], 3, t * p, t * p)

    def fold(self, tok, g, overlap, template=None):
        """n x C x t x t tile tokens -> C x hp x wp map."""
        t, s = self.t, g["s"]
        tok = tok.float()
        if template is not None:
            tok = tok - template[None].to(tok)
        win = window(t, overlap, tok.device)
        n, c = tok.shape[:2]
        cols = (tok * win).reshape(n, c * t * t).t()[None]                           # 1 x (C t t) x n
        acc = F.fold(cols, (g["Hc"], g["Wc"]), kernel_size=t, stride=s)[0]
        wsum = F.fold(win.reshape(1, t * t, 1).expand(1, t * t, n), (g["Hc"], g["Wc"]), kernel_size=t, stride=s)[0]
        return (acc / wsum)[:, g["py"]:g["py"] + g["hp"], g["px"]:g["px"] + g["wp"]]

    def _encode(self, x):
        """One encoder pass over a batch of tiles -> tuple of float32 maps (mixed precision inside)."""
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=self.amp and x.is_cuda):
            maps = self.enc(x)
        return tuple(m.float() for m in maps)

    def tile_tokens(self, tiles, grad_chunk=None):
        """n x 3 x T x T -> list (one per encoder layer) of n x C x t x t, computed in chunks.
        grad_chunk: None = no gradients (frozen encoder; chunks of tile_batch). n = gradients for the encoder's trained
        weights, n tiles per checkpointed segment (see the module text)."""
        grad = bool(grad_chunk) and torch.is_grad_enabled()
        step = int(grad_chunk) if grad else self.tile_batch
        outs = None
        with torch.set_grad_enabled(grad):
            for i in range(0, tiles.shape[0], step):
                x = tiles[i:i + step]
                maps = checkpoint(self._encode, x, use_reentrant=False) if grad else self._encode(x)
                outs = [[m] for m in maps] if outs is None else [o + [m] for o, m in zip(outs, maps)]
        return [torch.cat(o) for o in outs]

    def tokens(self, img, overlap=0.0, phase=None, generator=None, template=None, grad_chunk=None):
        """img: 3 x H x W, RGB in [0, 1], on the encoder's device. -> list of C x ceil(H/p) x ceil(W/p) (float32).
        grad_chunk: see tile_tokens (None: nothing here is recorded for gradients)."""
        grad = bool(grad_chunk) and torch.is_grad_enabled()
        with torch.set_grad_enabled(grad):
            if self.direct:
                h, w = img.shape[-2:]
                x = reflect_pad(img[None], 0, (-w) % self.p, 0, (-h) % self.p)
                maps = checkpoint(self._encode, x, use_reentrant=False) if grad else self._encode(x)
                return [m[0] for m in maps]
            g = self.grid(img.shape[-2], img.shape[-1], overlap, phase, generator)
            toks = self.tile_tokens(self.tiles(img, g), grad_chunk if grad else None)
            return [self.fold(tk, g, overlap, None if template is None else template[k]) for k, tk in enumerate(toks)]

    @torch.no_grad()
    def position_template(self, images, n_phases=4, generator=None):
        """Mean token of each in-tile position minus the mean over positions, per layer: (list of C x t x t, tiles
        used). images: iterable of 3 x H x W tensors (training images only). Only tiles that lie completely inside
        an image count; (None, 0) if there is none, or in direct mode."""
        if self.direct:
            return None, 0
        sums, count = None, 0
        for img in images:
            for _ in range(n_phases):
                g = self.grid(img.shape[-2], img.shape[-1], 0.0, "random", generator)
                tiles = self.tiles(img, g)
                # keep tiles that lie entirely inside the image (no reflected content)
                ys = torch.arange(g["ny"], device=img.device) * g["s"] - g["py"]
                xs = torch.arange(g["nx"], device=img.device) * g["s"] - g["px"]
                inside = ((ys >= 0) & (ys + self.t <= g["hp"]))[:, None] & ((xs >= 0) & (xs + self.t <= g["wp"]))[None, :]
                keep = inside.reshape(-1)
                if not keep.any():
                    continue
                toks = self.tile_tokens(tiles[keep])
                sums = [tk.sum(0) for tk in toks] if sums is None else [a + tk.sum(0) for a, tk in zip(sums, toks)]
                count += int(keep.sum())
        if not count:                                  # every image is smaller than a tile: nothing to estimate
            return None, 0
        means = [a / count for a in sums]
        return [m - m.mean(dim=(1, 2), keepdim=True) for m in means], count
