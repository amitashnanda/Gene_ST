"""Colour: tissue mask and Reinhard colour transfer.

Reinhard uses HistomicsTK's colour space and formulas (Ruderman lαβ on 0-255 RGB, natural log of LMS), with
these rules:
  * RGB channel order;
  * source statistics from tissue pixels only, never glass or empty lumen;
  * statistics computed once per image (training) or once per slide (Visium), never per patch;
  * glass and near-white pixels are protected (`prepare` + `reinhard_protected`):
      - glass REGION: smooth (low texture) and pale at 4 µm/px, opened and area-filtered so lumens and mucus pockets
        stay tissue; this also catches dim or vignetted glass in camera photos, which a colour rule alone misses;
      - the image's own glass colour (median of the glass region) is the white reference;
      - statistics: stained pixels (summed OD >= 0.15) outside the glass region;
      - output: stained pixels get the Reinhard transform; glass and near-white pixels (lumen, mucus) are white-balanced
        to neutral 240 (the padding colour); weight = (1 - feathered glass) x smoothstep in OD.
    Stretching non-tissue pixels by the tissue SD ratio would send them to arbitrary colours (pink or green glass).
    HistomicsTK's `mask_out` likewise keeps background out of the transform.
"""
import cv2
import numpy as np

_RGB2LMS = np.array([[0.3811, 0.5783, 0.0402],
                     [0.1967, 0.7244, 0.0782],
                     [0.0241, 0.1288, 0.8444]])
_LMS2LAB = np.diag([1 / np.sqrt(3), 1 / np.sqrt(6), 1 / np.sqrt(2)]) @ np.array([[1, 1, 1], [1, 1, -2], [1, -1, 0]])
_LMS2RGB = np.linalg.inv(_RGB2LMS)
_LAB2LMS = np.linalg.inv(_LMS2LAB)


def rgb_to_lab(rgb):
    x = rgb.reshape(-1, 3).astype(np.float64) @ _RGB2LMS.T
    x[x == 0] = np.spacing(1)                       # as HistomicsTK
    return (np.log(x) @ _LMS2LAB.T).reshape(rgb.shape)


def lab_to_rgb(lab):
    return (np.exp(lab.reshape(-1, 3) @ _LAB2LMS.T) @ _LMS2RGB.T).reshape(lab.shape)


def white_reference(rgb, top=0.02):
    """Per-channel median of the brightest `top` fraction of pixels (glass, or the camera's tinted background)."""
    g = rgb.mean(-1)
    return np.median(rgb[g >= np.quantile(g, 1 - top)], axis=0).astype(np.float64)


def od_sum(rgb, white):
    """Optical density relative to the image's own white reference, clipped at 0, summed over channels."""
    od = -np.log10((rgb.astype(np.float64) + 1.0) / (np.asarray(white, np.float64) + 1.0))
    return np.clip(od, 0, None).sum(-1)


def tissue_mask(rgb, od_threshold=0.15, top=0.02, white=None):
    """Stained pixels: summed optical density above `od_threshold`."""
    return od_sum(rgb, white_reference(rgb, top) if white is None else white) > od_threshold


def lab_stats(rgb, od_threshold=0.15, top=0.02, min_fraction=0.05):
    """-> (lab, mu[3], sd[3], tissue fraction). Statistics from tissue pixels (all pixels if too little tissue)."""
    lab = rgb_to_lab(rgb)
    m = tissue_mask(rgb, od_threshold, top)
    frac = float(m.mean())
    v = lab[m] if frac >= min_fraction else lab.reshape(-1, 3)
    return lab, v.mean(0), v.std(0), frac


def glass_region(rgb, white, k=8, win=5, std_max=3.0, od_max=0.25, open_r=3, min_area=156):
    """Glass at low resolution (k x coarser; 4 µm/px for 0.5 µm/px input): smooth (local grey SD < std_max over a
    win x win window) and pale (summed OD < od_max). Opening (radius open_r) and an area filter (min_area low-res px)
    drop thin or small smooth areas such as crypt lumens and mucus pockets. Returns a low-res bool mask."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA).astype(np.float32)
    g = small.mean(-1)
    m1, m2 = cv2.blur(g, (win, win)), cv2.blur(g * g, (win, win))
    std = np.sqrt(np.clip(m2 - m1 * m1, 0, None))
    m = ((std < std_max) & (od_sum(small, white) < od_max)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * open_r + 1,) * 2))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lbl]


def prepare(rgb, cc):
    """Per-image (or per-slide) colour bookkeeping shared by the statistics and the transform.
    cc: the `color` section of the config. -> dict(ref, wg, od, stained)."""
    white0 = white_reference(rgb, cc["white_ref_top_fraction"])
    gr = cc["glass_region"]
    glr = glass_region(rgb, white0, gr["lowres_factor"], gr["window"], gr["std_max"], gr["od_max"], gr["open_radius"],
                       gr["min_area_lowres"])
    h, w = rgb.shape[:2]
    wg = cv2.GaussianBlur(cv2.resize(glr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), (0, 0),
                          gr["feather_sigma_px"])
    glass = wg > 0.5
    ref = np.median(rgb[glass], 0).astype(np.float64) if glass.mean() >= 0.01 else white0
    od = od_sum(rgb, ref)
    stained = (od > cc["tissue_od_threshold"]) & ~glass
    return dict(ref=ref, wg=wg, od=od, stained=stained, glass_fraction=float(glass.mean()))


def stats_mask(prep, cc):
    """Pixels the source statistics use: stained (summed OD > threshold) outside the glass region; with too little
    stain, all non-glass pixels (or all pixels). -> (bool mask, stained fraction)."""
    m = prep["stained"]
    frac = float(m.mean())
    if frac < cc["min_tissue_fraction"]:                 # too little stain: all non-glass pixels (or all pixels)
        m = prep["wg"] < 0.5 if (prep["wg"] < 0.5).any() else np.ones(m.shape, bool)
    return m, frac


def region_stats(rgb, cc, prep=None):
    """-> (lab, mu[3], sd[3], stained fraction, prep). Statistics of stained, non-glass pixels."""
    prep = prep or prepare(rgb, cc)
    lab = rgb_to_lab(rgb)
    m, frac = stats_mask(prep, cc)
    v = lab[m]
    return lab, v.mean(0), v.std(0), frac, prep


def region_sums(lab, mask):
    """Sufficient statistics of the lαβ values under mask: (n, sum[3], sum of squares[3]), float64. Pooling these over
    the images of one slide gives the slide's statistics exactly (one set per scanned slide or donor)."""
    v = lab[mask].astype(np.float64)
    return int(len(v)), v.sum(0), (v * v).sum(0)


def pooled_stats(sums):
    """Mean and SD of the union of the pixel sets summarized by [(n, sum, sum of squares), ...]."""
    n = sum(s[0] for s in sums)
    s1 = np.sum([s[1] for s in sums], 0)
    s2 = np.sum([s[2] for s in sums], 0)
    mu = s1 / n
    return mu, np.sqrt(np.maximum(s2 / n - mu * mu, 0.0))


def reinhard_from_lab(lab, src_mu, src_sd, tgt_mu, tgt_sd):
    out = lab_to_rgb((lab - src_mu) / src_sd * tgt_sd + tgt_mu)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def reinhard(rgb, tgt_mu, tgt_sd, **kw):
    lab, mu, sd, _ = lab_stats(rgb, **kw)
    return reinhard_from_lab(lab, mu, sd, np.asarray(tgt_mu), np.asarray(tgt_sd))


def stain_weight(od, od_lo=0.02, od_hi=0.15):
    """Smoothstep in optical density: 0 for near-white pixels (od <= od_lo), 1 for stained pixels (od >= od_hi)."""
    x = np.clip((od - od_lo) / (od_hi - od_lo), 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def reinhard_protected(rgb, lab, src_mu, src_sd, tgt_mu, tgt_sd, prep, glass=240.0, od_lo=0.02, od_hi=0.15):
    """Reinhard for stained tissue, white balance for glass and near-white pixels; rounded once.

    rgb uint8 (H, W, 3); lab = rgb_to_lab(rgb); src_mu/src_sd from `region_stats`; prep from `prepare` (white
    reference `ref`, feathered glass weight `wg`, summed OD `od`). Weight of the Reinhard value:
    (1 - wg) x smoothstep(od; od_lo, od_hi). Returns (uint8 RGB, fraction of fully transformed pixels whose Reinhard
    value fell outside 0-255 and was clipped)."""
    t = lab_to_rgb((lab - np.asarray(src_mu)) / np.asarray(src_sd) * np.asarray(tgt_sd) + np.asarray(tgt_mu))
    g = rgb.astype(np.float64) * (glass / np.maximum(prep["ref"], 1.0))
    w = ((1.0 - prep["wg"]) * stain_weight(prep["od"], od_lo, od_hi))[..., None]
    out = w * t + (1.0 - w) * g
    full = w[..., 0] >= 0.999
    clipped = float(((t[full] < -0.5) | (t[full] > 255.5)).any(-1).mean()) if full.any() else 0.0
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), clipped


def reinhard_protected_tiled(rgb, src_mu, src_sd, targets, ref, wg, glass=240.0, od_lo=0.02, od_hi=0.15, rows=512):
    """reinhard_protected for large images (native-resolution copies, up to ~90 MP), in row strips, for several targets
    at once (the lαβ conversion is shared). Same arithmetic as reinhard_protected, so the result is identical to the
    whole-image call. rgb uint8 (H, W, 3); ref = white reference (the glass colour); wg = feathered glass weight (H, W);
    targets = {name: (mu[3], sd[3])}. Returns {name: (uint8 RGB, fraction of fully transformed pixels clipped)}."""
    H = rgb.shape[0]
    src_mu, src_sd = np.asarray(src_mu, np.float64), np.asarray(src_sd, np.float64)
    ref = np.asarray(ref, np.float64)
    outs = {k: np.empty_like(rgb) for k in targets}
    n_full, n_clip = 0, {k: 0 for k in targets}
    for y0 in range(0, H, rows):
        sl = slice(y0, min(H, y0 + rows))
        x = rgb[sl]
        z = (rgb_to_lab(x) - src_mu) / src_sd
        g = x.astype(np.float64) * (glass / np.maximum(ref, 1.0))
        w = ((1.0 - wg[sl]) * stain_weight(od_sum(x, ref), od_lo, od_hi))[..., None]
        full = w[..., 0] >= 0.999
        n_full += int(full.sum())
        for k, (mu_t, sd_t) in targets.items():
            t = lab_to_rgb(z * np.asarray(sd_t) + np.asarray(mu_t))
            if full.any():
                n_clip[k] += int(((t[full] < -0.5) | (t[full] > 255.5)).any(-1).sum())
            outs[k][sl] = np.clip(np.rint(w * t + (1.0 - w) * g), 0, 255).astype(np.uint8)
    return {k: (outs[k], n_clip[k] / n_full if n_full else 0.0) for k in targets}

