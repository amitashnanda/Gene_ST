"""Group keys and the crypt/gland-balanced group split.

Whole patients, slides or tissue pieces go to one side only. Within each splittable folder, the validation groups
are chosen so validation holds ~20 % of the folder's crypts AND ~20 % of its glands (same class proportions on both
sides). Score of a candidate set S of groups:
    |crypt_share(S) - t| + |gland_share(S) - t| + w * |image_share(S) - t|
Exhaustive search for few groups, seeded random search otherwise; ties -> more crypts, then lowest subset index.
"""
import json
import re
from pathlib import Path

import numpy as np

# The scanned in-house slides of each tissue piece: {"sahoo_A": [slide numbers], "sahoo_B": [slide numbers]}. A local file; the slides are not public.
SLIDE_GROUPS = Path(__file__).resolve().parents[2] / "dataset" / "slide_groups.json"


def tissue_piece(slide):
    groups = json.loads(SLIDE_GROUPS.read_text()) if SLIDE_GROUPS.is_file() else {}
    for name, slides in groups.items():
        if slide in map(str, slides):
            return name
    raise ValueError(f"slide {slide} is not listed in {SLIDE_GROUPS}")


def ruq_subset(name):
    if re.match(r"^\d{7}", name):
        return "sahoo"
    if name.startswith("2019_09_"):
        return "soni"
    m = re.match(r"^50HD(\d{4})\.png$", name)
    if m:
        return "icc50_hd" if int(m.group(1)) <= 94 else "icc50_soni"
    return "im12" if name == "im12.png" else "other"


def describe(code, name):
    """-> (group, subset, stain or None). Stain None means: take it from the set."""
    if code == "NCI":
        return name.split("_")[0], "camera", None
    if code == "BLB":
        return tissue_piece(name.split("_")[0]), "sahoo_patch", None
    if code == "RUQ":
        sub = ruq_subset(name)
        group = {"sahoo": None, "im12": "sahoo_B", "soni": "soni", "icc50_hd": "icc50", "icc50_soni": "icc50",
                 "other": "ruq_other"}[sub] or tissue_piece(name[:7])
        return group, sub, None
    if code == "UTP":
        return name.split(".ndpi")[0], "tile", None
    if code in ("GTX", "GT2"):
        return "-".join(name.split("-")[:2]), "patch", None
    if code == "DVS":
        m = re.match(r"^([A-Za-z0-9]+?)_+(A\d{3})-(\d+)", name)
        if not m:
            raise ValueError(f"unexpected Dataverse name {name}")
        return m.group(2), m.group(1), ("HE" if m.group(1) == "HE" else "IHC")
    raise ValueError(code)


def _scores(sums, tot, t, w_img):
    sh = sums[:, :3] / tot
    return np.abs(sh[:, 1] - t) + np.abs(sh[:, 2] - t) + w_img * np.abs(sh[:, 0] - t)


def choose_val_groups(keys, counts, target=0.2, w_img=0.5, exhaustive_max=22, n_samples=200_000, seed=0,
                      constraint=None, chunk=1 << 16):
    """keys: G group names; counts: (G, 4) [images, crypts, glands, H&E images].
    constraint(bits (n,G), sums (n,4)) -> bool (n,). Returns (selected keys, score, method)."""
    counts = np.asarray(counts, np.float64)
    G, tot = len(keys), counts[:, :3].sum(0)
    best = (np.inf, -np.inf, None)                     # (score, -crypts tie-break via max crypts, bits row)

    def consider(bits):
        nonlocal best
        sums = bits @ counts
        ok = (bits.sum(1) > 0) & (bits.sum(1) < G)
        if constraint is not None:
            ok &= constraint(bits, sums)
        if not ok.any():
            return
        sc = np.round(_scores(sums, tot, target, w_img), 9)
        sc[~ok] = np.inf
        order = np.lexsort((-sums[:, 1], sc))            # score asc, then crypts desc, then first occurrence
        i = order[0]
        if (sc[i], -sums[i, 1]) < (best[0], -best[1]):
            best = (sc[i], sums[i, 1], bits[i].copy())

    if G <= exhaustive_max:
        method = f"exhaustive over {2 ** G - 2:,} subsets"
        for start in range(1, 2 ** G - 1, chunk):
            idx = np.arange(start, min(start + chunk, 2 ** G - 1), dtype=np.int64)
            consider(((idx[:, None] >> np.arange(G)) & 1).astype(np.float64))
    else:
        method = f"seeded random search, {n_samples:,} subsets, seed {seed}"
        rng = np.random.default_rng(seed)
        for start in range(0, n_samples, chunk):
            n = min(chunk, n_samples - start)
            p = rng.uniform(0.05, 0.40, size=(n, 1))
            consider((rng.random((n, G)) < p).astype(np.float64))
    if best[2] is None:
        raise RuntimeError("no subset satisfies the constraints")
    return [k for k, b in zip(keys, best[2]) if b], float(best[0]), method
