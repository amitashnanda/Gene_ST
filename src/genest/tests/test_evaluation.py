#!/usr/bin/env python
"""Unit tests for genest.evaluation (any env with numpy + pycocotools; plain asserts).

Run: python src/genest/tests/test_evaluation.py
* rle_from_crop == pycocotools encode of the pasted full mask (random crops, also partly outside the frame)
* oracle: the ground truth scored as predictions gives AP 1.0 everywhere
* ap_from on all images == pycocotools accumulate() on noisy predictions (misses, shifts, wrong classes, extras)
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import evaluation as ev  # noqa: E402


def ellipse(cx, cy, rx, ry, n=24):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], 1).ravel().tolist()


def rle_of(poly, h, w):
    r = mask_utils.merge(mask_utils.frPyObjects([poly], h, w))
    r["counts"] = r["counts"].decode("ascii")
    return r


def synthetic_gt(seed=0):
    """3 images per domain; 3-6 ellipses each, alternating Crypt / Gland."""
    rng = np.random.default_rng(seed)
    images, anns, aid = [], [], 0
    for iid, dom in enumerate([d for d in ev.DOMAINS for _ in range(3)], 1):
        H, W = int(rng.integers(200, 400)), int(rng.integers(200, 400))
        images.append({"id": iid, "width": W, "height": H, "file_name": f"{iid}.png",
                       "extra": {"uid": f"U{iid}", "domain": dom}})
        for k in range(int(rng.integers(3, 7))):
            aid += 1
            poly = ellipse(rng.uniform(45, W - 45), rng.uniform(45, H - 45), rng.uniform(10, 35), rng.uniform(10, 35))
            r = rle_of(poly, H, W)
            anns.append({"id": aid, "image_id": iid, "category_id": 1 + k % 2, "segmentation": [poly],
                         "area": float(mask_utils.area(r)), "bbox": mask_utils.toBbox(r).tolist(), "iscrowd": 0})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns,
                  "categories": [{"id": 1, "name": "Crypt"}, {"id": 2, "name": "Gland"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex()
    return gt


def test_rle_from_crop():
    rng = np.random.default_rng(1)
    for _ in range(400):
        H, W = int(rng.integers(5, 60)), int(rng.integers(5, 60))
        h, w = int(rng.integers(1, 30)), int(rng.integers(1, 30))
        x1, y1 = int(rng.integers(-12, W + 4)), int(rng.integers(-12, H + 4))
        crop = rng.random((h, w)) < rng.uniform(0.05, 0.95)
        full = np.zeros((H, W), np.uint8)
        xa, ya, xb, yb = max(x1, 0), max(y1, 0), min(x1 + w, W), min(y1 + h, H)
        if xb > xa and yb > ya:
            full[ya:yb, xa:xb] = crop[ya - y1:yb - y1, xa - x1:xb - x1]
        rle = ev.rle_from_crop(crop, x1, y1, H, W)
        if not full.any():
            assert rle is None
            continue
        assert rle["size"] == [H, W]
        assert np.array_equal(mask_utils.decode(rle), full)
        assert rle["counts"] == mask_utils.encode(np.asfortranarray(full))["counts"].decode("ascii")


def test_oracle():
    gt = synthetic_gt()
    dets = []
    for a in gt.dataset["annotations"]:
        im = gt.imgs[a["image_id"]]
        dets.append({"image_id": a["image_id"], "category_id": a["category_id"], "score": 1.0, "bbox": a["bbox"],
                     "segmentation": rle_of(a["segmentation"][0], im["height"], im["width"])})
    m = ev.score(gt, dets, nb=50)
    for d, r in m["domains"].items():
        for c, v in r["classes"].items():
            assert abs(v["mask"]["AP"] - 1) < 1e-9 and abs(v["box"]["AP"] - 1) < 1e-9, (d, c, v)
            assert v["objects@0.25"]["F1"] == 1.0 and v["mask"]["AP_ci95"] == [1.0, 1.0], (d, c, v)
    assert abs(m["primary"]["value"] - 1) < 1e-9 and abs(m["selection"]["value"] - 1) < 1e-9
    assert "| he_ileum |" in ev.markdown(m, "oracle")


def test_matches_pycocotools():
    gt = synthetic_gt(2)
    rng = np.random.default_rng(3)
    dets = []
    for a in gt.dataset["annotations"]:
        if rng.random() < 0.2:
            continue                                                       # missed
        im = gt.imgs[a["image_id"]]
        poly = (np.asarray(a["segmentation"][0]).reshape(-1, 2) + rng.normal(0, 3, 2)).ravel().tolist()   # shifted
        r = rle_of(poly, im["height"], im["width"])
        cat = a["category_id"] if rng.random() > 0.1 else 3 - a["category_id"]                            # wrong class
        dets.append({"image_id": a["image_id"], "category_id": cat, "score": float(rng.uniform(0.2, 1)),
                     "segmentation": r, "bbox": mask_utils.toBbox(r).tolist()})
    for im in gt.dataset["images"]:                                       # false positives
        for _ in range(2):
            r = rle_of(ellipse(rng.uniform(30, im["width"] - 30), rng.uniform(30, im["height"] - 30), 12, 9),
                       im["height"], im["width"])
            dets.append({"image_id": im["id"], "category_id": int(rng.integers(1, 3)),
                         "score": float(rng.uniform(0, 0.6)), "segmentation": r, "bbox": mask_utils.toBbox(r).tolist()})
    for iou_type in ("segm", "bbox"):
        per, p = ev.per_image_tables(gt, dets, iou_type)
        ours = ev.ap_from(per, sorted(gt.getImgIds()), p)
        with contextlib.redirect_stdout(io.StringIO()):
            E = COCOeval(gt, gt.loadRes([dict(d) for d in dets]), iou_type)
            E.params.maxDets = [1, 10, ev.MAX_DET]
            E.params.areaRng, E.params.areaRngLbl = [[0, 1e10]], ["all"]
            E.evaluate()
            E.accumulate()
        prec = E.eval["precision"][:, :, :, 0, -1]                         # T x R x K
        ref = np.array([[prec[t, :, k].mean() if (prec[t, :, k] > -1).all() else np.nan
                         for k in range(prec.shape[2])] for t in range(prec.shape[0])])
        assert np.allclose(ours, ref, atol=1e-12, equal_nan=True), (iou_type, ours, ref)
        assert 0.2 < np.nanmean(ours) < 0.95                               # a non-trivial case
        n_gt = sum(per[(1, i)][3] for i in gt.getImgIds())
        o = ev.objects_at(per, 1, sorted(gt.getImgIds()), 0.0)
        assert o["TP"] + o["FN"] == n_gt


def test_paired_bootstrap_oracle():
    """Comparison: identical arms -> every paired difference is exactly 0 (image and group draws); the
    oracle beats an arm that misses half the objects, with a CI above 0."""
    gt = synthetic_gt(seed=2)
    for i, im in enumerate(gt.dataset["images"]):          # 3 groups per domain... and 6 for the group-level draws
        im["extra"].update(set="S", group=f"G{i}")
    full, half = [], []
    for a in gt.dataset["annotations"]:
        im = gt.imgs[a["image_id"]]
        d = {"image_id": a["image_id"], "category_id": a["category_id"], "score": 1.0, "bbox": a["bbox"],
             "segmentation": rle_of(a["segmentation"][0], im["height"], im["width"])}
        full.append(d)
        if a["id"] % 2:
            half.append(d)
    res = ev.paired_bootstrap(gt, {"ref": [full], "same": [full, full], "half": [half]}, nb=60, seed=1, min_groups=3)
    for k, v in res["draws"]["image"]["same"].items():
        assert np.allclose(v, res["draws"]["image"]["ref"][k]), k
    assert abs(res["point"]["ref"]["primary"] - 1) < 1e-9 and res["point"]["half"]["primary"] < 1
    dif = res["draws"]["image"]["ref"]["primary"] - res["draws"]["image"]["half"]["primary"]
    assert np.percentile(dif, 2.5) > 0
    assert res["draws"]["group"]["ref"], "group draws expected (3 groups per domain, min_groups 3)"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
