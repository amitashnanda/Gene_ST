#!/usr/bin/env python
"""Pictures of the two-level tiling on real validation photos (CPU only, no model is loaded).

  cd Gene_ST;  /path/to/envs/spatial/bin/python src/models/fm/audits/tiling_examples.py
        [--uids UID ...] [--tile 448] [--seed 0]
  -> results/fm/v3/analysis/tiling_examples/<uid>_tiling.png and index.md

One figure per photo:
  A  what the instance head sees: the whole photo (one context) with its annotated outlines;
  B  the encoder tiles of one training step: no overlap, random grid offset (Stitcher.grid(..., phase="random"));
  C  the encoder tiles of another training step: a different offset, so tile borders fall on other tissue;
  D  the encoder tiles at inference: 50 % overlap (every pixel lies in up to four tiles, tokens are blended);
  below: five tiles of B exactly as the encoder receives them (Stitcher.tiles, reflection padding included).
The geometry comes from the same code that training and inference use (stitch.Stitcher). No tile is ever written to
disk: the data on disk are whole photos (dataset/derived/v3/raw_0.5um), and tiles are cut in GPU memory at every step.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]                # src/models/fm: common, data, engine, ...
from common import load_config, now  # noqa: E402
from data import WholeImages  # noqa: E402
from stitch import Stitcher, reflect_pad  # noqa: E402

CFG = load_config()
INK, INK2 = "#0b0b0b", "#52514e"
CRYPT, TILE, GLAND = "#2a78d6", "#eb6834", "#1baf7a"       # categorical slots 1-3 of the reference palette
HALO = [pe.Stroke(linewidth=3.2, foreground="white"), pe.Normal()]
DOMAIN = {"he_ileum": "H&E ileum", "he_colon": "H&E colon", "ihc": "IHC"}


class _Patch14:
    """Stands in for the encoder: only its patch size is needed for the tile geometry."""
    patch = 14


def tile_boxes(g, p, t):
    """Tile rectangles (x0, y0, side) in photo pixels, row-major, as Stitcher.tiles orders them."""
    return [((ix * g["s"] - g["px"]) * p, (iy * g["s"] - g["py"]) * p, t * p) for iy in range(g["ny"]) for ix in range(g["nx"])]


def n_cut(polys, boxes, cat):
    """Objects of a class that do NOT lie completely inside any single tile."""
    cut = 0
    for c, q in polys:
        if c != cat:
            continue
        x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
        cut += not any(x1 >= bx and y1 >= by and x2 <= bx + s and y2 <= by + s for bx, by, s in boxes)
    return cut


def draw_photo(ax, img, g, p, t, polys, ext, lw=1.3, pad=True):
    """The photo in place on the common canvas `ext` = (x left, x right, y top, y bottom) in photo pixels; with pad=True
    the reflected padding of grid g is drawn too (dimmed). Outlines on top."""
    h, w = img.shape[-2:]
    left, top = (g["px"] * p, g["py"] * p) if pad else (0, 0)
    right, bottom = (g["Wc"] * p - left - w, g["Hc"] * p - top - h) if pad else (0, 0)
    canvas = reflect_pad(img[None].float(), left, right, top, bottom)[0].permute(1, 2, 0).numpy().astype(np.uint8)
    ax.imshow(canvas, extent=(-left, w + right, h + bottom, -top), interpolation="antialiased")
    for (x, y, ww, hh) in ((-left, -top, left, top + h + bottom), (w, -top, right, top + h + bottom), (0, -top, w, top), (0, h, w, bottom)):
        if ww > 0 and hh > 0:
            ax.add_patch(Rectangle((x, y), ww, hh, facecolor="white", alpha=0.62, edgecolor="none"))
    ax.add_patch(Rectangle((0, 0), w, h, fill=False, edgecolor=INK, linewidth=1.0))
    for c, q in polys:
        ax.plot(np.r_[q[:, 0], q[0, 0]], np.r_[q[:, 1], q[0, 1]], color=CRYPT if c == 1 else GLAND, linewidth=lw, path_effects=[pe.Stroke(linewidth=lw + 1.4, foreground="white"), pe.Normal()])
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[3], ext[2])
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def draw_grid(ax, boxes, numbers=True, lw=1.6, highlight=()):
    for k, (x, y, s) in enumerate(boxes):
        ax.add_patch(Rectangle((x, y), s, s, fill=False, edgecolor=TILE, linewidth=lw, path_effects=[pe.Stroke(linewidth=lw + 1.6, foreground="white"), pe.Normal()]))
        if numbers:
            ax.text(x + 12, y + 14, str(k + 1), fontsize=8, color=INK, va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.9))
    for k in highlight:
        x, y, s = boxes[k]
        ax.add_patch(Rectangle((x, y), s, s, facecolor=TILE, alpha=0.20, edgecolor=TILE, linewidth=2.6))


def caption(ax, head, lines):
    """Panel heading above the axes: one bold line and up to two plain lines, all in ink (never in a series colour)."""
    n = len(lines)
    ax.annotate(head, (0, 1), xytext=(0, 6 + 15 * n), xycoords="axes fraction", textcoords="offset points", fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom", annotation_clip=False)
    for k, ln in enumerate(lines):
        ax.annotate(ln, (0, 1), xytext=(0, 5 + 15 * (n - 1 - k)), xycoords="axes fraction", textcoords="offset points", fontsize=10.5, color=INK2, ha="left", va="bottom", annotation_clip=False)


def figure(it, st, tile, seed, out):
    img, polys = it["image"], it["polys"]
    h, w = img.shape[-2:]
    p, t = st.p, st.t
    n_c, n_g = sum(c == 1 for c, _ in polys), sum(c == 2 for c, _ in polys)
    gen = torch.Generator().manual_seed(seed)
    gb = st.grid(h, w, 0.0, "random", gen)
    gc = st.grid(h, w, 0.0, "random", gen)
    gd = st.grid(h, w, 0.5, None)
    bb, bc, bd = tile_boxes(gb, p, t), tile_boxes(gc, p, t), tile_boxes(gd, p, t)
    # one canvas for all four panels, so that the photo sits at the same place and scale in each
    m = 24
    ext = (min(-g["px"] * p for g in (gb, gc, gd)) - m, max((g["Wc"] - g["px"]) * p for g in (gb, gc, gd)) + m,
           min(-g["py"] * p for g in (gb, gc, gd)) - m, max((g["Hc"] - g["py"]) * p for g in (gb, gc, gd)) + m)
    ratio = (ext[3] - ext[2]) / (ext[1] - ext[0])
    pw = 7.55                                                    # panel width in inches
    fh = 2 * (pw * ratio + 0.95) + 3.35 + 1.05
    fig = plt.figure(figsize=(15.6, fh), dpi=110, facecolor="#fcfcfb")
    gs = fig.add_gridspec(3, 10, height_ratios=[pw * ratio, pw * ratio, 2.75], hspace=0.95 / (pw * ratio) * 1.15, wspace=0.12,
                          left=0.012, right=0.988, top=1 - 1.95 / fh, bottom=0.008)
    axa, axb = fig.add_subplot(gs[0, :5]), fig.add_subplot(gs[0, 5:])
    axc, axd = fig.add_subplot(gs[1, :5]), fig.add_subplot(gs[1, 5:])

    draw_photo(axa, img, gb, p, t, polys, ext, lw=1.5, pad=False)
    caption(axa, "A  What the instance head sees", ["the whole photo as one context: token map + image stem", f"{n_c} crypts and {n_g} glands, none cut by the method"])
    draw_photo(axb, img, gb, p, t, polys, ext)
    draw_grid(axb, bb)
    caption(axb, "B  Encoder tiles, training step 1", [f"{len(bb)} tiles of {tile} px, no overlap, random grid offset ({gb['px'] * p}, {gb['py'] * p}) px",
                                                        f"cut by a tile border: {n_cut(polys, bb, 1)} of {n_c} crypts, {n_cut(polys, bb, 2)} of {n_g} glands"])
    draw_photo(axc, img, gc, p, t, polys, ext)
    draw_grid(axc, bc)
    caption(axc, "C  Encoder tiles, training step 2", [f"{len(bc)} tiles, another random offset ({gc['px'] * p}, {gc['py'] * p}) px: borders fall on other tissue",
                                                        f"cut by a tile border: {n_cut(polys, bc, 1)} of {n_c} crypts, {n_cut(polys, bc, 2)} of {n_g} glands"])
    draw_photo(axd, img, gd, p, t, polys, ext)
    draw_grid(axd, bd, numbers=False, lw=0.9)
    mid = (gd["ny"] // 2) * gd["nx"] + gd["nx"] // 2                # one tile and its right and lower neighbours
    hl = [k for k in (mid, mid + 1, mid + gd["nx"]) if k < len(bd)]
    draw_grid(axd, [bd[k] for k in hl], numbers=False, lw=0.0, highlight=range(len(hl)))
    caption(axd, "D  Encoder tiles at inference", [f"{len(bd)} tiles with 50 % overlap (three neighbours shaded)",
                                                    "each pixel lies in up to four tiles; tokens are blended, centre-weighted"])

    # five tiles of B as the encoder receives them: spread over the grid, one of them touching the padding
    tiles = st.tiles(img.float(), gb).numpy().astype(np.uint8)
    inside = [k for k, (x, y, s) in enumerate(bb) if x >= 0 and y >= 0 and x + s <= w and y + s <= h]
    edge = [k for k in range(len(bb)) if k not in inside]
    pick = list(np.array(inside)[np.linspace(0, len(inside) - 1, min(4, len(inside))).round().astype(int)]) if inside else []
    pick = sorted(set(int(k) for k in pick)) + ([edge[len(edge) // 2]] if edge else [])
    pick = (pick + [k for k in range(len(bb)) if k not in pick])[:5]
    for j, k in enumerate(pick):
        ax = fig.add_subplot(gs[2, 2 * j:2 * j + 2])
        x0, y0, s = bb[k]
        ax.imshow(tiles[k].transpose(1, 2, 0), extent=(x0, x0 + s, y0 + s, y0), interpolation="antialiased")
        for c, q in polys:
            ax.plot(np.r_[q[:, 0], q[0, 0]], np.r_[q[:, 1], q[0, 1]], color=CRYPT if c == 1 else GLAND, linewidth=1.4, path_effects=[pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()])
        ax.set_xlim(x0, x0 + s)
        ax.set_ylim(y0 + s, y0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(TILE)
            sp.set_linewidth(2.2)
        ax.set_title(f"tile {k + 1} of B" + ("" if k in inside else " (partly reflected padding)"), fontsize=10, color=INK2, pad=4)
        if j == 0:
            ax.annotate(f"What the encoder receives: five tiles of B, each {tile} x {tile} px = {tile * 0.5:.0f} µm across", (0, 1), xytext=(0, 24), xycoords="axes fraction",
                        textcoords="offset points", fontsize=12, fontweight="bold", color=INK, ha="left", va="bottom", annotation_clip=False)

    um = 0.5
    fig.text(0.012, 1 - 0.38 / fh, f"{it['uid']}   {DOMAIN.get(it['domain'], it['domain'])}   {w} x {h} px at {um} µm/px = {w * um / 1000:.2f} x {h * um / 1000:.2f} mm",
             fontsize=14, color=INK, ha="left", va="top", fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=CRYPT, lw=2.2, label="crypt outline (annotation)"), Line2D([], [], color=GLAND, lw=2.2, label="gland outline (annotation)"),
                        Line2D([], [], color=TILE, lw=2.2, label="encoder tile border"), Patch(facecolor="#e9e9e6", edgecolor=INK2, label="reflected padding (dimmed): encoded, then dropped")],
               loc="upper left", bbox_to_anchor=(0.006, 1 - 0.66 / fh), ncol=4, frameon=False, fontsize=10.5, labelcolor=INK, handlelength=1.6, columnspacing=1.8)
    f = out / f"{it['uid']}_tiling.png"
    fig.savefig(f, facecolor=fig.get_facecolor())
    plt.close(fig)
    return f, dict(uid=it["uid"], domain=it["domain"], size=f"{w} x {h}", crypts=n_c, glands=n_g, tiles_train=len(bb), cut_b=n_cut(polys, bb, 1), cut_c=n_cut(polys, bc, 1),
                   tiles_infer=len(bd), offset_b=(gb["px"] * p, gb["py"] * p), offset_c=(gc["px"] * p, gc["py"] * p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uids", nargs="*", help="validation photos to draw (default: per domain, the photo with most crypts among those of 1,400-2,600 px)")
    ap.add_argument("--tile", type=int, default=448)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ds = WholeImages(CFG, "val")
    if a.uids:
        idx = [i for i in range(len(ds)) if ds.meta(i)["extra"]["uid"] in set(a.uids)]
    else:
        idx = []
        for d in DOMAIN:
            cand = [(sum(c == 1 for c, _ in ds.items[i][1]), i) for i in range(len(ds))
                    if ds.meta(i)["extra"]["domain"] == d and 1400 <= max(ds.meta(i)["height"], ds.meta(i)["width"]) <= 2600]
            if cand:
                idx.append(max(cand)[1])
    st = Stitcher(_Patch14(), tile=a.tile, amp=False)
    out = Path(CFG["paths"]["results"]) / "analysis" / "tiling_examples"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in idx:
        f, r = figure(ds[i], st, a.tile, a.seed, out)
        rows.append((f, r))
        print(f"{f}: {r}")
    lines = [f"# Tiling examples ({now()})", "",
             f"Made by `src/models/fm/audits/tiling_examples.py` with the tile geometry of `src/models/fm/core/stitch.py` (encoder tiles of {a.tile} px at 0.5 µm/px).",
             "Tiles are cut in GPU memory at every step; no tile is stored on disk. The instance head always works on the whole photo.", "",
             "| Photo | Domain | Size (px) | Crypts / glands | Training tiles | Crypts cut by a tile border (two random offsets) | Inference tiles (50 % overlap) |", "|---|---|---|---|---|---|---|"]
    for f, r in rows:
        lines.append(f"| `{f.name}` | {DOMAIN.get(r['domain'], r['domain'])} | {r['size']} | {r['crypts']} / {r['glands']} | {r['tiles_train']} | {r['cut_b']} and {r['cut_c']} of {r['crypts']} | {r['tiles_infer']} |")
    (out / "index.md").write_text("\n".join(lines) + "\n")
    print(f"written: {out / 'index.md'}")


if __name__ == "__main__":
    main()
