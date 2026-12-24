"""Prediction-level (late) fusion of the instance predictions of different models. CPU only; no model is run or trained.

Every member is a finished model with stored predictions in one common format (COCO results: RLE masks in one image
frame, class 1 = Crypt, 2 = Gland, score). Nothing in this file knows which architecture made a prediction.

The rule (steps 2 to 4 fixed before any ensemble was scored; members.yaml):
  1. SCORES. "plain": the members' own scores, nothing is fitted (the main version). "calibrated": the score of each member and class is mapped to the chance that the detection is right: the target of a
     detection is the share of the ten COCO overlap thresholds (0.50, 0.55, ... 0.95) at which it is a true positive in
     COCO's greedy matching of that member's own detections; the map is an isotonic regression (it never changes the
     order of a member's detections). Cross-fitted: the map used for the photos of a patient / slide group is fitted
     without any photo of that group.
  2. MATCHING, per class: detections in descending score; each starts an object and takes, from every other
     member, the best-scored free detection whose outline overlaps it by at least `iou_same`.
  3. SCORE of an object = sum of its members' scores / number of members in the ensemble (a member that does
     not see the object counts as 0).
  4. OUTLINE = the pixels where the score-weighted vote of the object's members reaches one half (an object of one
     member keeps that member's outline; of two, the outline of the better-scored one).
Nothing removes objects of different classes that overlap: a crypt and a gland at one place stay two entries, each with
the score its own votes give (as for the single models).
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pycocotools import mask as mu

ROOT = Path(__file__).resolve().parents[3]
CATS = (1, 2)
CLASS = {1: "Crypt", 2: "Gland"}
THRS = np.linspace(0.5, 0.95, 10)
IOU_STORE = 0.4                    # pairs of detections below this overlap are never looked at again
TIE = 1e-3                         # keeps the order of a member's detections inside a flat piece of its calibration map


def enc(seg):
    c = seg["counts"]
    return {"size": seg["size"], "counts": c.encode() if isinstance(c, str) else c}


def iou_matrix(A, B):
    """Mask IoU of two lists of RLEs (float64, len(A) x len(B)); in pieces, because pycocotools has had trouble with
    long lists under numpy 2."""
    if not A or not B:
        return np.zeros((len(A), len(B)))
    out = np.zeros((len(A), len(B)))
    for i in range(0, len(A), 200):
        for j in range(0, len(B), 200):
            b = B[j:j + 200]
            out[i:i + 200, j:j + 200] = np.asarray(mu.iou(A[i:i + 200], b, [0] * len(b))).reshape(len(A[i:i + 200]), len(b))
    return out


def match(iou):
    """COCO's greedy matching (area all, no crowd): iou D x G with the detections in descending score order
    -> T x D, true where the detection is a true positive."""
    D, G = iou.shape
    out = np.zeros((len(THRS), D), bool)
    if not D or not G:
        return out
    cand = [[(g, float(iou[d, g])) for g in np.flatnonzero(iou[d] >= 0.5 - 1e-9)] for d in range(D)]
    for t, thr in enumerate(THRS):
        used = [False] * G
        lim = min(thr, 1 - 1e-10)
        for d in range(D):
            best, g0 = lim, -1
            for g, v in cand[d]:
                if used[g] or v < best:
                    continue
                best, g0 = v, g
            if g0 >= 0:
                used[g0] = True
                out[t, d] = True
    return out


def gt_rles(anns, H, W):
    """{class: [RLE]} of one photo's annotations, as pycocotools makes them."""
    out = {c: [] for c in CATS}
    for a in anns:
        s = a["segmentation"]
        out[a["category_id"]].append(mu.merge(mu.frPyObjects(s, H, W)) if isinstance(s, list) else enc(s))
    return out


def targets(dets, gts):
    """Calibration target of every detection of ONE member on ONE photo (see the rule, step 1)."""
    t = np.zeros(len(dets))
    for c in CATS:
        idx = np.array([i for i, d in enumerate(dets) if d["category_id"] == c], int)
        if not len(idx):
            continue
        idx = idx[np.argsort([-dets[i]["score"] for i in idx], kind="mergesort")][:300]
        m = match(iou_matrix([enc(dets[i]["segmentation"]) for i in idx], gts[c]))
        t[idx] = m.mean(0)
    return t


# ---------------------------------------------------------------------------------------------------- calibration

def fit_map(scores, target):
    """Isotonic map score -> chance of being right, as the break points of a piecewise linear function."""
    from sklearn.isotonic import IsotonicRegression
    if len(scores) < 2:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    r = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(scores, target)
    return np.asarray(r.X_thresholds_, float), np.asarray(r.y_thresholds_, float)


def apply_map(m, scores):
    return np.interp(scores, m[0], m[1]) + TIE * np.asarray(scores)


# ---------------------------------------------------------------------------------------------------- one photo

def build(H, W, dets_by_member, min_score=0.0, pools=None):
    """Everything the fusion needs of one photo.
    dets_by_member: {member index: [detections]}; pools: groups of member indices that are ever fused with each other
    (default: all with all)."""
    m, c, s, box, crops, rles, boxes_in = [], [], [], [], [], [], []
    for k, dets in dets_by_member.items():
        for d in dets:
            if d["score"] < min_score:
                continue
            r = enc(d["segmentation"])
            x, y, w, h = (int(v) for v in mu.toBbox(r))
            if w <= 0 or h <= 0:
                continue
            m.append(k)
            c.append(d["category_id"])
            s.append(float(d["score"]))
            box.append((x, y, w, h))
            rles.append(r)
            crops.append(mu.decode(r)[y:y + h, x:x + w].astype(bool))
    ph = SimpleNamespace(H=H, W=W, m=np.array(m, int), c=np.array(c, int), s=np.array(s, float), box=box, crops=crops, rles=rles)
    n = len(m)
    ph.neigh = [[] for _ in range(n)]
    pools = pools or [sorted(dets_by_member)]
    for pool in pools:
        for cat in CATS:
            idx = np.flatnonzero((ph.c == cat) & np.isin(ph.m, list(pool)))
            if len(idx) < 2:
                continue
            R = [rles[i] for i in idx]
            M = iou_matrix(R, R)
            for a, b in zip(*np.nonzero(np.triu(M >= IOU_STORE, 1))):
                i, j = int(idx[a]), int(idx[b])
                if ph.m[i] != ph.m[j]:
                    ph.neigh[i].append((j, float(M[a, b])))
                    ph.neigh[j].append((i, float(M[a, b])))
    if len(pools) > 1:                                     # a pair can be in two pools
        ph.neigh = [sorted(set(v)) for v in ph.neigh]
    return ph


def vote(ph, mem, q):
    """Score-weighted majority outline of the detections `mem` -> (crop, x1, y1)."""
    x1 = min(ph.box[i][0] for i in mem)
    y1 = min(ph.box[i][1] for i in mem)
    x2 = max(ph.box[i][0] + ph.box[i][2] for i in mem)
    y2 = max(ph.box[i][1] + ph.box[i][3] for i in mem)
    acc = np.zeros((y2 - y1, x2 - x1), np.float64)
    w = np.maximum(q[mem], 1e-9)
    for i, wi in zip(mem, w):
        x, y, bw, bh = ph.box[i]
        acc[y - y1:y - y1 + bh, x - x1:x - x1 + bw] += wi * ph.crops[i]
    return acc >= 0.5 * w.sum() - 1e-12, x1, y1


def fuse(ph, members, q, iou_same=0.6, keep=0.001, max_det=300, min_raw=0.0):
    """One photo, one ensemble. members: member indices; q: calibrated (or raw) score of every detection of `ph`.
    -> {class: [(score, RLE, box, member detections)]} in descending score order."""
    from genest.evaluation import rle_from_crop
    M = len(members)
    use = np.isin(ph.m, list(members)) & (ph.s >= min_raw) & (q > 0)
    out = {}
    for cat in CATS:
        idx = np.flatnonzero(use & (ph.c == cat))
        idx = idx[np.lexsort((ph.m[idx], -ph.s[idx], -q[idx]))]        # score, then raw score, then member: no dependence on the order the files were read in
        taken = np.zeros(len(ph.m), bool)
        res = []
        for i in idx:
            if taken[i]:
                continue
            taken[i] = True
            mem, seen = [int(i)], {int(ph.m[i])}
            for j, v in sorted(ph.neigh[i], key=lambda t: (-q[t[0]], -ph.s[t[0]], ph.m[t[0]])):
                if v >= iou_same and use[j] and not taken[j] and int(ph.m[j]) not in seen:
                    mem.append(j)
                    seen.add(int(ph.m[j]))
                    taken[j] = True
            score = float(q[mem].sum() / M)
            if score >= keep:
                res.append((score, mem))
        res.sort(key=lambda t: -t[0])
        done = []
        for score, mem in res[:max_det]:
            if len(mem) == 1:
                r, b = ph.rles[mem[0]], ph.box[mem[0]]
            else:
                crop, x1, y1 = vote(ph, mem, q)
                ys, xs = np.nonzero(crop)
                if not len(ys):
                    r, b = ph.rles[mem[0]], ph.box[mem[0]]
                else:
                    b = (x1 + int(xs.min()), y1 + int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
                    r = enc(rle_from_crop(crop, x1, y1, ph.H, ph.W))
            done.append((score, r, b, mem))
        out[cat] = done
    return out


def as_coco(image_id, fused, key="image_id"):
    return [{key: image_id, "category_id": c, "score": s, "bbox": [int(v) for v in b],
             "segmentation": {"size": [int(v) for v in r["size"]], "counts": r["counts"].decode() if isinstance(r["counts"], bytes) else r["counts"]}}
            for c in CATS for s, r, b, _ in fused[c]]


def tables(fused, gts):
    """What COCO's accumulate needs of one photo: {class: (scores, T x D matches, number of annotated objects)}."""
    out = {}
    for c in CATS:
        out[c] = (np.array([f[0] for f in fused[c]], float), match(iou_matrix([f[1] for f in fused[c]], gts[c])), len(gts[c]))
    return out


# ---------------------------------------------------------------------------------------------------- AP from the tables

REC = np.linspace(0, 1, 101)


class Pooled:
    """Detections of one class over a set of photos, sorted once; AP for any photo weights (bootstrap counts)."""

    def __init__(self, per, imgs, cat):
        parts = [per[(cat, i)] for i in imgs]
        self.n = np.array([p[2] for p in parts], float)
        s = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
        o = np.argsort(-s, kind="mergesort")
        self.img = np.concatenate([np.full(len(p[0]), k) for k, p in enumerate(parts)])[o].astype(int) if len(s) else np.zeros(0, int)
        self.tp = np.concatenate([p[1] for p in parts], 1)[:, o] if len(s) else np.zeros((len(THRS), 0), bool)
        self.s = s[o]

    def ap(self, w=None):
        """-> T values (AP at each overlap threshold)."""
        w = np.ones(len(self.n)) if w is None else w
        npig = float((self.n * w).sum())
        if npig == 0:
            return np.full(len(THRS), np.nan)
        wd = w[self.img] if len(self.img) else np.zeros(0)
        sel = wd > 0
        wd, tp = wd[sel], self.tp[:, sel]
        out = np.zeros(len(THRS))
        if not len(wd):
            return out
        ctp = np.cumsum(tp * wd, 1)
        tot = np.cumsum(wd)
        for t in range(len(THRS)):
            rc = ctp[t] / npig
            pr = ctp[t] / (tot + np.spacing(1))
            pr = np.maximum.accumulate(pr[::-1])[::-1]
            k = np.searchsorted(rc, REC, side="left")
            ok = k < len(pr)
            out[t] = pr[k[ok]].sum() / len(REC)
        return out


def metrics(per, dom, weights=None):
    """Mask AP50:95 (and AP50, AP75) per class and domain, the primary metric, and the overall number.
    per: {(class, photo): (scores, matches, n)}; dom: {domain: [photos]} with 'all'."""
    out = {}
    for d, imgs in dom.items():
        for c in CATS:
            a = Pooled(per, imgs, c).ap(None if weights is None else weights[d])
            out[f"{CLASS[c].lower()}_{d}"] = float(np.mean(a))
            out[f"{CLASS[c].lower()}50_{d}"], out[f"{CLASS[c].lower()}75_{d}"] = float(a[0]), float(a[5])
    out["primary"] = (out["crypt_he_ileum"] + out["crypt_he_colon"]) / 2
    out["overall"] = (out["crypt_all"] + out["gland_all"]) / 2
    return out


METRICS = ("primary", "crypt_he_ileum", "crypt_he_colon", "crypt_ihc", "gland_he_ileum", "gland_he_colon", "gland_ihc")


def paired(per_a, per_b, gt_imgs, dom, nb=1000, seed=0, min_groups=5):
    """Paired bootstrap of a - b over the same photos, as genest.evaluation.paired_bootstrap draws them: photos within a
    domain, and independent groups (patient / slide) within a domain where there are at least `min_groups` (the one-donor
    ileum then keeps its photo draws). -> {metric: (difference, [image interval], [group interval])}."""
    rng = np.random.default_rng(seed)
    D = [d for d in ("he_ileum", "he_colon", "ihc") if dom.get(d)]
    draw = {"image": {}, "group": {}}
    for d in D:
        imgs = dom[d]
        draw["image"][d] = [np.bincount(rng.integers(0, len(imgs), len(imgs)), minlength=len(imgs)).astype(float) for _ in range(nb)]
        groups = {}
        for k, i in enumerate(imgs):
            groups.setdefault(gt_imgs[i], []).append(k)
        keys = sorted(groups)
        if len(keys) >= min_groups:
            w = []
            for _ in range(nb):
                v = np.zeros(len(imgs))
                for j in rng.integers(0, len(keys), len(keys)):
                    v[groups[keys[j]]] += 1
                w.append(v)
            draw["group"][d] = w
        else:
            draw["group"][d] = draw["image"][d]
    P = {(x, d, c): Pooled(per, dom[d], c) for x, per in (("a", per_a), ("b", per_b)) for d in D for c in CATS}
    val = {(x, d, c): float(np.mean(P[(x, d, c)].ap())) for (x, d, c) in P}

    def all_metrics(get):
        o = {f"{CLASS[c].lower()}_{d}": get(d, c) for d in D for c in CATS}
        o["primary"] = (o["crypt_he_ileum"] + o["crypt_he_colon"]) / 2
        return o
    point = {x: all_metrics(lambda d, c, x=x: val[(x, d, c)]) for x in "ab"}
    iv = {}
    for kind in ("image", "group"):
        rows = []
        for b in range(nb):
            va = all_metrics(lambda d, c: float(np.mean(P[("a", d, c)].ap(draw[kind][d][b]))))
            vb = all_metrics(lambda d, c: float(np.mean(P[("b", d, c)].ap(draw[kind][d][b]))))
            rows.append([va[k] - vb[k] for k in METRICS])
        iv[kind] = np.nanpercentile(np.array(rows), [2.5, 97.5], axis=0)
    return {k: (point["a"][k] - point["b"][k], iv["image"][:, n].tolist(), iv["group"][:, n].tolist()) for n, k in enumerate(METRICS)}


def load_json(p):
    return json.loads(Path(p).read_text())
