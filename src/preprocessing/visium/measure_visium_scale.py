#!/usr/bin/env python
"""Pixel size of the Visium images from the printed fiducial frame (CPU, read-only). The fiducials lie on a hexagonal lattice with a pitch of 150 um
(150.6 x 130.1 um on the small-intestine slides at their 0.1725 um/px, which was measured from the 100 um spot grid). Prints: lattice periods of every slide, then the
size of the large-intestine patches (preview um/px / full-resolution pixels per preview pixel, by template matching)."""
import numpy as np, cv2
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from pathlib import Path
B = str(Path(__file__).resolve().parents[3] / "dataset/inference_dataset") + "/"
def load(p, f):
    im = Image.open(B + p).convert("RGB"); W, H = im.size
    if f != 1: im.draft("RGB", (W // 8, H // 8)); im = im.resize((round(W / f), round(H / f)), Image.BOX)
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY).astype(np.float32), W, H
def dots(g):
    """Dark round dots (fiducials): difference of Gaussians, local maxima; positions in the outer frame only."""
    best = None
    for s in (3.0, 4.0, 5.0, 6.0, 7.0):
        d = cv2.GaussianBlur(g, (0, 0), s * 1.6) - cv2.GaussianBlur(g, (0, 0), s); m = cv2.dilate(d, np.ones((int(3 * s) | 1,) * 2)); t = np.percentile(d, 99.2); pk = np.argwhere((d == m) & (d > max(t, 2.0))); yx = pk
        if best is None or d.max() > best[0]: best = (d.max(), s, yx, d)
    return best
def grid_pitch(yx, H, W):
    """Pitch of regularly spaced dots along the frame: most common nearest-neighbour distance."""
    from scipy.spatial import cKDTree
    t = cKDTree(yx); d, _ = t.query(yx, k=2); h, e = np.histogram(d[:, 1], bins=np.arange(5, 80, .25)); k = h.argmax(); sel = d[:, 1][(d[:, 1] > e[k] - 1) & (d[:, 1] < e[k] + 1.25)]; return float(np.median(sel)), len(sel)
def spectrum_pitch(g, lo, hi):
    """Dominant period of the outer margin strips (px), from the autocorrelation of the high-passed image."""
    H, W = g.shape; hp = g - cv2.GaussianBlur(g, (0, 0), 12); out = []
    for strip in (hp[:, : W // 8], hp[:, -W // 8:], hp[: H // 8].T, hp[-H // 8:].T):
        s = strip - strip.mean(); F = np.fft.rfft(s, n=4096, axis=0); P = (np.abs(F) ** 2).sum(1); f = np.fft.rfftfreq(4096); ok = (f > 1 / hi) & (f < 1 / lo); k = np.flatnonzero(ok)[P[ok].argmax()]; a, b, c = P[k - 1:k + 2]; kk = k + .5 * (a - c) / (a - 2 * b + c); out.append(4096 / kk)
    return out
for name, p, f, um in (("SI A1", "small_intestine/A1.jpg", 16, .1725), ("SI B1", "small_intestine/B1.jpg", 16, .1725), ("SI C1", "small_intestine/C1.jpg", 16, .1725), ("SI D1", "small_intestine/D1.jpg", 16, .1725), ("LI A1", "large_intestine/A1.png", 1, None), ("LI A2", "large_intestine/A2.png", 1, None)):
    g, W, H = load(p, f); px = um * f if um else None; sc = 4.5 / (px or 4.5); v, s, yx, d = dots(g)
    y0, x0 = yx.min(0); y1, x1 = yx.max(0); pit, n = grid_pitch(yx, *g.shape)
    print(f"{name}: image {W} x {H}, analysed {g.shape[1]} x {g.shape[0]} px" + (f" at {px:.3f} um/px" if px else "") + f"; {len(yx)} dark dots, size sigma {s}; extent {x1 - x0} x {y1 - y0} px" + (f" = {(x1 - x0) * px:.0f} x {(y1 - y0) * px:.0f} um" if px else "") + f"; nearest-dot distance {pit:.2f} px ({n} dots)" + (f" = {pit * px:.1f} um" if px else ""))
    sp = spectrum_pitch(g, 15 * sc if um else 15, 70 * sc if um else 70); print("    strongest period in the four margins (px):", [round(x, 2) for x in sp], *(["= um:", [round(x * px, 1) for x in sp]] if px else []))

BL = B + "large_intestine/"
for s, px in (("A1", 150.0 / 35.665), ("A2", 150.0 / 35.295)):                 # preview um/px from the fiducial lattice (pitch 150 um)
    g = cv2.cvtColor(cv2.imread(BL + s + ".png"), cv2.COLOR_BGR2GRAY).astype(np.float32); rows = [l.split() for l in open(BL + f"old_patches_{s}/patch_coords.txt").read().splitlines()[1:] if l.strip()]
    pats = [(r, cv2.cvtColor(cv2.imread(BL + f"old_patches_{s}/" + r[0]), cv2.COLOR_BGR2GRAY)) for r in rows[:8]]; best = []
    for f in np.arange(2.5, 5.001, 0.005):
        sc = []
        for r, p in pats:
            x0, y0, x1, y1 = map(int, r[1:5]); q = cv2.resize(p, (max(8, round((x1 - x0) / f)), max(8, round((y1 - y0) / f))), interpolation=cv2.INTER_AREA).astype(np.float32); X, Y = round(x0 / f), round(y0 / f)
            if X + q.shape[1] > g.shape[1] or Y + q.shape[0] > g.shape[0]: sc.append(0); continue
            sc.append(float(np.corrcoef(g[Y:Y + q.shape[0], X:X + q.shape[1]].ravel(), q.ravel())[0, 1]))
        best.append((np.mean(sc), f))
    best.sort(reverse=True); m, f = best[0]; same = all(p.shape[1] == int(r[3]) - int(r[1]) for r, p in pats)
    print(f"{s}: preview {px:.3f} um/px; full-resolution pixels per preview pixel {f:.3f} (correlation {m:.3f}); patches stored at full resolution: {same}; patch pixel size {px / f:.4f} um/px (with the small-intestine frame as ruler, 150.6 um: {px * 150.6 / 150 / f:.4f})")
