"""Model-agnostic evaluation of instance predictions on the 0.5 µm/px ground truth.

Predictions use one format for every model (COCO results): {image_id, category_id (1 Crypt, 2 Gland), segmentation
(compressed RLE in the 0.5 µm/px frame), bbox [x, y, w, h], score}, with the image ids of
dataset/derived/raw_0.5um/coco/val.json.

Reported per domain (all, he_ileum, he_colon, ihc) and class:
* COCO mask and box AP50:95, AP50, AP75 (area 'all', up to 300 detections per image; AP is read from the
  precision table because pycocotools' printed summary is hard-wired to 100 detections);
* object precision / recall / F1 at IoU 0.5, at score 0.25 and at the score that maximizes F1 over all validation
  images;
* 95 % bootstrap CIs of mask AP50:95 (images resampled with replacement within each domain).
Primary metric: Crypt mask AP50:95 on H&E = mean of H&E ileum and H&E colon.
Per-image tables + `ap_from` give the same AP as pycocotools (tests/test_evaluation.py).
"""
import contextlib
import io

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASSES = {1: "Crypt", 2: "Gland"}
DOMAINS = ("he_ileum", "he_colon", "ihc")
MAX_DET = 300
THRS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def load_gt(path):
    with contextlib.redirect_stdout(io.StringIO()):
        return COCO(str(path))


def domain_images(gt, img_ids=None):
    ids = sorted(gt.getImgIds()) if img_ids is None else sorted(img_ids)
    out = {"all": ids}
    for d in DOMAINS:
        out[d] = [i for i in ids if gt.imgs[i].get("extra", {}).get("domain") == d]
    return out


def rle_from_crop(crop, x1, y1, H, W):
    """Compressed COCO RLE (str counts) of an H x W mask equal to `crop` placed at (x1, y1), zero elsewhere.
    Only the crop's column band is run-length encoded (COCO RLE is column-major), so the cost is H x crop width,
    not H x W. Parts outside the frame are dropped. Returns None for an empty mask."""
    crop = np.asarray(crop, bool)
    x1, y1 = int(x1), int(y1)
    if x1 < 0:
        crop, x1 = crop[:, -x1:], 0
    if y1 < 0:
        crop, y1 = crop[-y1:, :], 0
    crop = crop[: max(0, H - y1), : max(0, W - x1)]
    h, w = crop.shape
    if h == 0 or w == 0 or not crop.any():
        return None
    band = np.zeros((H, w), np.uint8)
    band[y1:y1 + h] = crop
    flat = band.ravel(order="F")
    edges = np.flatnonzero(np.diff(flat)) + 1
    runs = np.diff(np.concatenate(([0], edges, [flat.size]))).tolist()
    if flat[0]:
        runs = [0] + runs
    runs[0] += x1 * H
    tail = (W - x1 - w) * H
    if tail:
        if len(runs) % 2:            # runs alternate zeros, ones, ...: odd length ends with zeros
            runs[-1] += tail
        else:
            runs.append(tail)
    rle = mask_utils.frPyObjects({"size": [H, W], "counts": runs}, H, W)
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def per_image_tables(gt, dets, iou_type="segm", img_ids=None):
    """pycocotools evaluate() (area 'all', maxDets 300) -> per (category, image): scores, matched (T, D),
    ignored (T, D), number of non-ignored GT; and the params."""
    ids = sorted(gt.getImgIds()) if img_ids is None else sorted(img_ids)
    with contextlib.redirect_stdout(io.StringIO()):
        E = COCOeval(gt, gt.loadRes([dict(d) for d in dets]) if dets else COCO(), iou_type)
        E.params.imgIds = ids
        E.params.maxDets = [1, 10, MAX_DET]
        E.params.areaRng, E.params.areaRngLbl = [[0, 1e10]], ["all"]
        if not dets:
            E.params.catIds = sorted(gt.getCatIds())
        E.evaluate()
    p = E.params
    T, I, md = len(p.iouThrs), len(p.imgIds), p.maxDets[-1]
    per = {}
    for k, cat in enumerate(p.catIds):
        for i, img in enumerate(p.imgIds):
            e = E.evalImgs[k * I + i] if E.evalImgs else None
            if e is None:
                n_gt = len(gt.getAnnIds(imgIds=[img], catIds=[cat], iscrowd=False))
                per[(cat, img)] = (np.zeros(0), np.zeros((T, 0), bool), np.zeros((T, 0), bool), n_gt)
                continue
            per[(cat, img)] = (np.asarray(e["dtScores"][:md], float), np.asarray(e["dtMatches"][:, :md] > 0),
                               np.asarray(e["dtIgnore"][:, :md], bool), int(np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)))
    return per, p


def ap_from(per, imgs, p):
    """COCO accumulate() for a multiset of images -> T x K precision-averaged AP (NaN where a class has no GT)."""
    T, R = len(p.iouThrs), len(p.recThrs)
    out = np.full((T, len(p.catIds)), np.nan)
    for k, cat in enumerate(p.catIds):
        parts = [per[(cat, i)] for i in imgs]
        npig = sum(x[3] for x in parts)
        if npig == 0:
            continue
        s = np.concatenate([x[0] for x in parts]) if parts else np.zeros(0)
        if s.size == 0:
            out[:, k] = 0.0
            continue
        order = np.argsort(-s, kind="mergesort")
        m = np.concatenate([x[1] for x in parts], 1)[:, order]
        ig = np.concatenate([x[2] for x in parts], 1)[:, order]
        tpc = np.cumsum(m & ~ig, 1).astype(float)
        fpc = np.cumsum(~m & ~ig, 1).astype(float)
        for t in range(T):
            rc = tpc[t] / npig
            pr = tpc[t] / (fpc[t] + tpc[t] + np.spacing(1))
            pr = np.maximum.accumulate(pr[::-1])[::-1]
            inds = np.searchsorted(rc, p.recThrs, side="left")
            q = np.zeros(R)
            ok = inds < len(pr)
            q[ok] = pr[inds[ok]]
            out[t, k] = q.mean()
    return out


def objects_at(per, cat, imgs, thr):
    """Object precision / recall / F1 at IoU 0.5 for detections with score >= thr (COCO greedy matching)."""
    tp = fp = ngt = 0
    for i in imgs:
        s, m, ig, n = per[(cat, i)]
        keep = s >= thr
        tp += int((m[0] & ~ig[0] & keep).sum())
        fp += int((~m[0] & ~ig[0] & keep).sum())
        ngt += n
    fn = ngt - tp
    return {"P": tp / (tp + fp) if tp + fp else 0.0, "R": tp / ngt if ngt else float("nan"),
            "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan"), "TP": tp, "FP": fp, "FN": fn}


def _ap_dict(ap_tk, k):
    col = ap_tk[:, k]
    return {"AP": float(np.nanmean(col)) if np.isfinite(col).any() else float("nan"),
            "AP50": float(col[0]), "AP75": float(col[5])}


def score(gt, dets, img_ids=None, nb=1000, seed=0):
    """Full metrics dict for one set of predictions (see module docstring)."""
    dom = domain_images(gt, img_ids)
    per_m, p = per_image_tables(gt, dets, "segm", dom["all"])
    per_b, _ = per_image_tables(gt, dets, "bbox", dom["all"])
    cats = list(p.catIds)
    best_thr = {}
    for cat in cats:
        f1 = [objects_at(per_m, cat, dom["all"], t)["F1"] for t in THRS]
        best_thr[CLASSES[cat]] = float(THRS[int(np.nanargmax(f1))]) if np.isfinite(f1).any() else 0.25
    rng = np.random.default_rng(seed)
    out = {"n_detections": len(dets), "best_f1_threshold": best_thr, "domains": {}}
    boot = {}
    for d, imgs in dom.items():
        if not imgs:
            continue
        apm, apb = ap_from(per_m, imgs, p), ap_from(per_b, imgs, p)
        draws = [rng.integers(0, len(imgs), len(imgs)) for _ in range(nb)]
        bm = np.array([np.nanmean(ap_from(per_m, [imgs[j] for j in dr], p), 0) for dr in draws])   # nb x K
        boot[d] = bm
        res = {"n_images": len(imgs), "classes": {}}
        for k, cat in enumerate(cats):
            name = CLASSES[cat]
            ci = np.nanpercentile(bm[:, k], [2.5, 97.5]) if np.isfinite(bm[:, k]).any() else [np.nan, np.nan]
            res["classes"][name] = {
                "n_gt": int(sum(per_m[(cat, i)][3] for i in imgs)),
                "mask": {**_ap_dict(apm, k), "AP_ci95": [float(ci[0]), float(ci[1])]},
                "box": _ap_dict(apb, k),
                "objects@0.25": objects_at(per_m, cat, imgs, 0.25),
                "objects@best": {"thr": best_thr[name], **objects_at(per_m, cat, imgs, best_thr[name])}}
        res["mask_AP_mean_classes"] = float(np.nanmean([res["classes"][CLASSES[c]]["mask"]["AP"] for c in cats]))
        out["domains"][d] = res
    k_c = cats.index(1)
    he = [d for d in ("he_ileum", "he_colon") if d in out["domains"]]
    if he:
        prim = float(np.mean([out["domains"][d]["classes"]["Crypt"]["mask"]["AP"] for d in he]))
        pb = np.mean([boot[d][:, k_c] for d in he], 0)
        out["primary"] = {"name": "Crypt mask AP50:95 on H&E (mean of ileum and colon)", "value": prim,
                          "ci95": [float(x) for x in np.nanpercentile(pb, [2.5, 97.5])], "domains": he}
    dd = [d for d in DOMAINS if d in out["domains"]]
    out["selection"] = {"name": "mean mask AP50:95 (mean of classes) over H&E ileum, H&E colon and IHC",
                        "value": float(np.mean([out["domains"][d]["mask_AP_mean_classes"] for d in dd])) if dd else float("nan")}
    return out


def paired_bootstrap(gt, runs, img_ids=None, nb=1000, seed=0, min_groups=5):
    """Paired comparison of arms on the same validation images.

    runs: {arm: [dets of seed 0, dets of seed 1, ...]} (COCO result lists in the same ground-truth frame).
    The same bootstrap draws are used for every arm and seed, so differences between arms are paired. Per draw, an
    arm's value is the mean over its seeds. Two kinds of draws per domain:
      'image': validation images resampled with replacement within the domain;
      'group': independent groups (set, group: patient / slide / donor) resampled within the domain, all their images
               kept; only for domains with >= min_groups groups (else None; H&E ileum is one donor).
    Returns {"point": {arm: {metric: value}}, "draws": {"image"|"group": {arm: {metric: array(nb)}}}} with metrics
    crypt_<domain>, gland_<domain> (mask AP50:95) and primary (mean of crypt H&E ileum and colon)."""
    dom = domain_images(gt, img_ids)
    tabs = {a: [per_image_tables(gt, d, "segm", dom["all"]) for d in dl] for a, dl in runs.items()}
    p = next(iter(tabs.values()))[0][1]
    kc, kg = list(p.catIds).index(1), list(p.catIds).index(2)
    rng = np.random.default_rng(seed)
    draws_by_kind = {"image": {}, "group": {}}
    for d in DOMAINS:
        imgs = dom.get(d) or []
        if not imgs:
            continue
        draws_by_kind["image"][d] = [[imgs[j] for j in rng.integers(0, len(imgs), len(imgs))] for _ in range(nb)]
        groups = {}
        for i in imgs:
            ex = gt.imgs[i].get("extra", {})
            groups.setdefault((ex.get("set"), ex.get("group")), []).append(i)
        keys = sorted(groups)
        if len(keys) >= min_groups:
            draws_by_kind["group"][d] = [[i for j in rng.integers(0, len(keys), len(keys)) for i in groups[keys[j]]]
                                         for _ in range(nb)]

    def metrics_for(arm, sel):                                   # sel: {domain: image multiset}
        vals = {}
        for d, ims in sel.items():
            aps = np.array([ap_from(per, ims, pp) for per, pp in tabs[arm]])        # seeds x T x K
            m = np.nanmean(aps, 1)                                                  # seeds x K (mean over IoU thr.)
            vals[f"crypt_{d}"] = float(np.nanmean(m[:, kc]))
            vals[f"gland_{d}"] = float(np.nanmean(m[:, kg]))
        he = [vals[f"crypt_{d}"] for d in ("he_ileum", "he_colon") if f"crypt_{d}" in vals]
        if len(he) == 2:
            vals["primary"] = float(np.mean(he))
        return vals

    point = {a: metrics_for(a, {d: dom[d] for d in DOMAINS if dom.get(d)}) for a in runs}
    out = {"point": point, "draws": {}, "n_seeds": {a: len(v) for a, v in runs.items()},
           "n_groups": {d: len({(gt.imgs[i].get("extra", {}).get("set"), gt.imgs[i].get("extra", {}).get("group"))
                                for i in dom[d]}) for d in DOMAINS if dom.get(d)}}
    for kind, per_dom in draws_by_kind.items():
        res = {a: {} for a in runs}
        for b in range(nb):
            sel = {d: per_dom[d][b] if d in per_dom else (draws_by_kind["image"][d][b] if kind == "group" else None)
                   for d in draws_by_kind["image"]}
            sel = {d: s for d, s in sel.items() if s is not None}
            for a in runs:
                for k, v in metrics_for(a, sel).items():
                    res[a].setdefault(k, []).append(v)
        out["draws"][kind] = {a: {k: np.array(v) for k, v in m.items()} for a, m in res.items()}
    return out


def markdown(metrics, title):
    f = lambda v: "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"  # noqa: E731
    md = [f"# {title}", ""]
    if "primary" in metrics:
        pr = metrics["primary"]
        md += [f"**Primary: {pr['name']} = {f(pr['value'])}** (95 % CI {f(pr['ci95'][0])}–{f(pr['ci95'][1])})", ""]
    def both(r, kind, a):                                    # mean of the classes of one domain
        v = [c[kind][a] for c in r["classes"].values() if c[kind][a] is not None and np.isfinite(c[kind][a])]
        return float(np.mean(v)) if v else float("nan")

    if "all" in metrics["domains"]:
        r = metrics["domains"]["all"]
        md += [f"Overall (all {r['n_images']} photos, mean of the classes): mask AP50:95 {f(both(r, 'mask', 'AP'))}, "
               f"box AP50:95 {f(both(r, 'box', 'AP'))}", ""]
    md += [f"Mean over the domains: {metrics['selection']['name']} = {f(metrics['selection']['value'])} "
           "(reported for continuity; best.pt is not chosen by it)",
           f"Detections scored: {metrics['n_detections']:,}; best-F1 score thresholds: "
           + ", ".join(f"{k} {v:.2f}" for k, v in metrics["best_f1_threshold"].items()), "",
           "| domain | images | class | GT | mask AP50:95 [95 % CI] | mask AP50 | mask AP75 | box AP50:95 | box AP50 | box AP75 | "
           "F1@0.25 (P / R) | F1@best (thr) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d, r in metrics["domains"].items():
        for name, c in r["classes"].items():
            m, b, o, ob = c["mask"], c["box"], c["objects@0.25"], c["objects@best"]
            md.append(f"| {d} | {r['n_images']} | {name} | {c['n_gt']} | {f(m['AP'])} [{f(m['AP_ci95'][0])}, "
                      f"{f(m['AP_ci95'][1])}] | {f(m['AP50'])} | {f(m['AP75'])} | {f(b['AP'])} | {f(b['AP50'])} | {f(b['AP75'])} | "
                      f"{f(o['F1'])} ({f(o['P'])} / {f(o['R'])}) | {f(ob['F1'])} ({ob['thr']:.2f}) |")
        md.append(f"| {d} | {r['n_images']} | both (mean) | {sum(c['n_gt'] for c in r['classes'].values())} | {f(both(r, 'mask', 'AP'))} | "
                  f"{f(both(r, 'mask', 'AP50'))} | {f(both(r, 'mask', 'AP75'))} | {f(both(r, 'box', 'AP'))} | {f(both(r, 'box', 'AP50'))} | "
                  f"{f(both(r, 'box', 'AP75'))} |  |  |")
    return "\n".join(md) + "\n"
