"""ViT-Adapter-style adapter for the two-scale model, in its reading form.

ViT-Adapter (Chen et al., ICLR 2023; github.com/czczup/ViT-Adapter, Apache-2.0) gives a plain ViT a convolutional
"spatial prior" branch with three scales (1/8, 1/16 and 1/32 of the image). At several depths the branch and the ViT
exchange information: an injector writes the branch into the ViT's tokens; an extractor reads the tokens into the
branch with multi-scale deformable attention, followed by a convolutional feed-forward block. The UNI paper used it
with a trained encoder that reads the whole image in one pass.

Here the encoder computes its tokens on tiles, at two pixel sizes, and may be frozen. So only the READING direction is
used, as DINOv3 does with a frozen encoder: nothing is written into the encoder. The modules are ports of the
original's SpatialPriorModule, Extractor, ConvFFN and MSDeformAttn, with these differences:
  * group normalization instead of synchronized batch normalization (a step holds one photo per GPU);
  * the branch lives on the DECODER grid (the whole photo): its three scales are the pyramid cells of 8, 16 and 32
    decoder pixels, and its width is the pyramid's (256), not the encoder's (1024);
  * at each depth the extractor reads the stitched token maps of that depth of BOTH encoder passes: they are the two
    feature levels of one multi-scale deformable attention (one level with a single encoder scale);
  * all positions are computed in float32 (a large photo has more cells than bfloat16 can tell apart);
  * the tokens of the last depth are added to every level by position (the original's add_vit_feature);
  * the deformable attention is the pure-PyTorch function of the transformers library (grid_sample): no compiled
    operator.
Output: the pyramid P2..P5 (strides 4, 8, 16, 32 of the decoder grid, `ch` channels each), as model.Adapter gives it.
"""
import math

import torch
import torch.nn as nn
from transformers.models.mask2former.modeling_mask2former import multi_scale_deformable_attention


def group_norm(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 16, c)


class SpatialPrior(nn.Module):
    """Convolution branch on the decoder image -> feature maps at strides 4, 8, 16, 32, `dim` channels each."""

    def __init__(self, inplanes=64, dim=256):
        super().__init__()
        conv = lambda cin, cout, s: [nn.Conv2d(cin, cout, 3, s, 1, bias=False), group_norm(cout), nn.ReLU(inplace=True)]  # noqa: E731
        self.stem = nn.Sequential(*conv(3, inplanes, 2), *conv(inplanes, inplanes, 1), *conv(inplanes, inplanes, 1), nn.MaxPool2d(3, 2, 1))
        self.conv2 = nn.Sequential(*conv(inplanes, 2 * inplanes, 2))
        self.conv3 = nn.Sequential(*conv(2 * inplanes, 4 * inplanes, 2))
        self.conv4 = nn.Sequential(*conv(4 * inplanes, 4 * inplanes, 2))
        self.fc = nn.ModuleList([nn.Conv2d(c, dim, 1) for c in (inplanes, 2 * inplanes, 4 * inplanes, 4 * inplanes)])

    def forward(self, x):
        c1 = self.stem(x)
        c2 = self.conv2(c1)
        c3 = self.conv3(c2)
        c4 = self.conv4(c3)
        return [f(c) for f, c in zip(self.fc, (c1, c2, c3, c4))]


class MSDeformAttn(nn.Module):
    """Multi-scale deformable attention (Deformable DETR): every query looks at `n_points` learned positions around its
    own position in each of `n_levels` feature maps, per head. Initialized as the original: the points start on rings
    around the query's position, with equal weights."""

    def __init__(self, dim=256, n_levels=2, n_heads=8, n_points=4, ratio=0.5):
        super().__init__()
        inner = int(dim * ratio)
        if inner % n_heads:
            raise ValueError(f"dim x ratio = {inner} is not a multiple of {n_heads} heads")
        self.n_levels, self.n_heads, self.n_points, self.inner = n_levels, n_heads, n_points, inner
        self.sampling_offsets = nn.Linear(dim, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(dim, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(dim, inner)
        self.output_proj = nn.Linear(inner, dim)
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        th = torch.arange(n_heads, dtype=torch.float32) * (2.0 * math.pi / n_heads)
        grid = torch.stack([th.cos(), th.sin()], -1)
        grid = (grid / grid.abs().max(-1, keepdim=True)[0]).view(n_heads, 1, 1, 2).repeat(1, n_levels, n_points, 1)
        for i in range(n_points):
            grid[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid.reshape(-1))
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        for lin in (self.value_proj, self.output_proj):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.constant_(lin.bias, 0.0)

    def forward(self, query, ref, value, shapes):
        """query: B x Nq x C. ref: B x Nq x L x 2, the query's position (x, y) in each level's map, as a fraction of
        that map's width and height. value: B x sum(h w) x C, the levels one after another, row by row. shapes: [(h, w)]
        of the levels. -> B x Nq x C. Offsets are counted in cells of the level they point into."""
        b, nq, _ = query.shape
        v = self.value_proj(value).view(b, value.shape[1], self.n_heads, self.inner // self.n_heads)
        off = self.sampling_offsets(query).view(b, nq, self.n_heads, self.n_levels, self.n_points, 2)
        w = self.attention_weights(query).view(b, nq, self.n_heads, self.n_levels * self.n_points).softmax(-1)
        w = w.view(b, nq, self.n_heads, self.n_levels, self.n_points)
        cells = torch.tensor([[s[1], s[0]] for s in shapes], dtype=query.dtype, device=query.device)          # (w, h) per level
        loc = ref[:, :, None, :, None, :] + off / cells[None, None, None, :, None, :]
        return self.output_proj(multi_scale_deformable_attention(v, [tuple(int(k) for k in s) for s in shapes], loc, w))


class ConvFFN(nn.Module):
    """Feed-forward block with a depthwise 3 x 3 convolution applied to each of the branch's scales on its own grid."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        self.dw = nn.Conv2d(hidden, hidden, 3, 1, 1, bias=True, groups=hidden)
        self.act = nn.GELU()

    def forward(self, x, sizes):
        x = self.fc1(x)
        out, o = [], 0
        for h, w in sizes:
            t = x[:, o:o + h * w].transpose(1, 2).reshape(x.shape[0], -1, h, w)
            out.append(self.dw(t).flatten(2).transpose(1, 2))
            o += h * w
        return self.fc2(self.act(torch.cat(out, 1)))


class Extractor(nn.Module):
    """The branch (queries) reads token maps (values) with deformable attention, then the convolutional feed-forward."""

    def __init__(self, dim, n_levels, n_heads=8, n_points=4, deform_ratio=0.5, cffn_ratio=0.25):
        super().__init__()
        self.query_norm, self.feat_norm, self.ffn_norm = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MSDeformAttn(dim, n_levels, n_heads, n_points, deform_ratio)
        self.ffn = ConvFFN(dim, int(dim * cffn_ratio))

    def forward(self, query, ref, feat, shapes, sizes):
        query = query + self.attn(self.query_norm(query), ref, self.feat_norm(feat), shapes)
        return query + self.ffn(self.ffn_norm(query), sizes)


class VitAdapterRead(nn.Module):
    """Token maps of several depths (one or two encoder scales) + the decoder image -> pyramid P2..P5.
    Same call as model.Adapter: forward(tokens, dimg, tokens2=None); token_stride / coarse_stride in decoder pixels."""

    def __init__(self, enc_dim, n_token_maps, token_stride, ch=256, strides=(4, 8, 16, 32), coarse_stride=None, inplanes=64, n_heads=8, n_points=4,
                 deform_ratio=0.5, cffn_ratio=0.25):
        super().__init__()
        if tuple(strides) != (4, 8, 16, 32):
            raise ValueError("the convolution branch has the strides 4, 8, 16, 32")
        self.strides, self.token_stride, self.coarse_stride, self.n_maps, self.ch = tuple(strides), token_stride, coarse_stride, n_token_maps, ch
        n_levels = 2 if coarse_stride else 1
        self.spm = SpatialPrior(inplanes, ch)
        self.level_embed = nn.Parameter(torch.zeros(3, ch))
        nn.init.normal_(self.level_embed)
        self.proj = nn.ModuleList([nn.Linear(enc_dim, ch) for _ in range(n_token_maps)])                       # fine tokens of each depth
        self.proj2 = nn.ModuleList([nn.Linear(enc_dim, ch) for _ in range(n_token_maps)]) if coarse_stride else None
        self.extract = nn.ModuleList([Extractor(ch, n_levels, n_heads, n_points, deform_ratio, cffn_ratio) for _ in range(n_token_maps)])
        self.last = nn.Conv2d(enc_dim, ch, 1)                               # tokens of the last depth, added to every level by position
        self.last2 = nn.Conv2d(enc_dim, ch, 1) if coarse_stride else None
        self.up = nn.ConvTranspose2d(ch, ch, 2, 2)
        self.norm = nn.ModuleList([group_norm(ch) for _ in strides])

    @staticmethod
    def centres(sizes, device):
        """Centres (x, y) of the branch's cells in decoder pixels: the three scales one after another, row by row."""
        pos = []
        for (h, w), s in zip(sizes, (8, 16, 32)):
            ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * s
            xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * s
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            pos.append(torch.stack((gx, gy), -1).reshape(-1, 2))
        return torch.cat(pos)

    def forward(self, tokens, dimg, tokens2=None):
        """tokens: list of 1 x C x hp x wp (one per depth); dimg: 1 x 3 x Hd x Wd in [0, 1] (Hd, Wd multiples of 32);
        tokens2: the same depths from the coarse pass, or None."""
        from model import resample_tokens                                   # here: model.py imports this module
        if (tokens2 is None) != (self.proj2 is None):
            raise ValueError("the adapter was built for " + ("two token scales" if self.proj2 is not None else "one token scale"))
        if len(tokens) != self.n_maps:
            raise ValueError(f"{len(tokens)} token maps given, the adapter was built for {self.n_maps}")
        c1, c2, c3, c4 = self.spm((dimg - 0.5) / 0.25)                      # in the caller's precision
        with torch.autocast(dimg.device.type, enabled=False):               # positions and attention in float32
            c1, c2, c3, c4 = (c.float() for c in (c1, c2, c3, c4))
            sizes = [tuple(int(k) for k in c.shape[-2:]) for c in (c2, c3, c4)]
            c = torch.cat([x.flatten(2).transpose(1, 2) + self.level_embed[i] for i, x in enumerate((c2, c3, c4))], 1)
            pos = self.centres(sizes, dimg.device)
            scales = [(tokens, self.token_stride, self.proj)] + ([(tokens2, self.coarse_stride, self.proj2)] if tokens2 is not None else [])
            for i in range(self.n_maps):
                feats, shapes, refs = [], [], []
                for maps, stride, proj in scales:
                    hp, wp = (int(k) for k in maps[i].shape[-2:])
                    feats.append(proj[i](maps[i].float().flatten(2).transpose(1, 2)))
                    shapes.append((hp, wp))
                    refs.append(pos / torch.tensor([wp * stride, hp * stride], dtype=torch.float32, device=pos.device))   # the token map covers wp x stride decoder pixels
                c = self.extract[i](c, torch.stack(refs, 1)[None], torch.cat(feats, 1), shapes, sizes)
            n2, n3 = sizes[0][0] * sizes[0][1], sizes[1][0] * sizes[1][1]
            c2 = c[:, :n2].transpose(1, 2).reshape(1, self.ch, *sizes[0])
            c3 = c[:, n2:n2 + n3].transpose(1, 2).reshape(1, self.ch, *sizes[1])
            c4 = c[:, n2 + n3:].transpose(1, 2).reshape(1, self.ch, *sizes[2])
            c1 = self.up(c2) + c1
            outs = []
            for k, (cm, s) in enumerate(zip((c1, c2, c3, c4), self.strides)):
                v = resample_tokens(self.last(tokens[-1].float()), self.token_stride, s, cm.shape[-2:])
                if tokens2 is not None:
                    v = v + resample_tokens(self.last2(tokens2[-1].float()), self.coarse_stride, s, cm.shape[-2:])
                outs.append(self.norm[k](cm + v))
            return outs
