#!/usr/bin/env python
"""Checks of the fusion code (CPU, about a minute). Run: cd Gene_ST; PYTHONPATH=src:src/models:src/models/ensemble <env spatial python> src/models/ensemble/tests/test_fuse.py"""
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/models/ensemble")]
import fuse as F                                                              # noqa: E402
from genest import evaluation as ge                                           # noqa: E402
from pycocotools import mask as mu                                            # noqa: E402
import yaml                                                                   # noqa: E402

C = yaml.safe_load((ROOT / "src/models/ensemble/configs/members.yaml").read_text())
GT = ge.load_gt(ROOT / C["paths"]["val_json"])
N_PHOTOS = 30
ids = sorted(GT.getImgIds())[:: max(1, 245 // N_PHOTOS)]


def dets_of(name, w="averaged"):
    m = C["members"][name]
    by = {i: [] for i in ids}
    for p in json.loads((ROOT / m["run"] / m["eval"] / m["weights"][w] / "predictions_val.json").read_text()):
        if p["image_id"] in by:
            by[p["image_id"]].append(p)
    return by


def blob(H, W, x, y, r):
    yy, xx = np.mgrid[:H, :W]
    return ((xx - x) ** 2 + (yy - y) ** 2 <= r * r).astype(np.uint8)


def det(mask, score, cat=1):
    e = mu.encode(np.asfortranarray(mask))
    return dict(image_id=1, category_id=cat, score=score, segmentation=dict(size=[int(v) for v in e["size"]], counts=e["counts"].decode()))


def test_long_lists():
    """mask IoU of more than 255 objects at once equals the pairwise values"""
    D = [F.enc(det(blob(60, 60, 10 + k % 40, 10 + (k // 40) % 40, 5), .5)["segmentation"]) for k in range(420)]
    M = F.iou_matrix(D, D)
    for a, b in ((0, 1), (300, 301), (410, 3), (255, 256)):
        assert abs(M[a, b] - float(mu.iou([D[a]], [D[b]], [0])[0][0])) < 1e-12
    assert np.allclose(np.diag(M), 1)


def test_matching_equals_coco():
    """our matching and AP equal pycocotools (genest.evaluation) on real predictions"""
    A = dets_of("hibou_l")
    per, p = ge.per_image_tables(GT, [d for v in A.values() for d in v], "segm", ids)
    mine = {}
    for i in ids:
        H, W = GT.imgs[i]["height"], GT.imgs[i]["width"]
        g = F.gt_rles([a for a in GT.loadAnns(GT.getAnnIds(imgIds=[i]))], H, W)
        for c in F.CATS:
            d = sorted((x for x in A[i] if x["category_id"] == c), key=lambda x: -x["score"])
            m = F.match(F.iou_matrix([F.enc(x["segmentation"]) for x in d], g[c]))
            mine[(c, i)] = (np.array([x["score"] for x in d]), m, len(g[c]))
            s, mm, ig, n = per[(c, i)]
            assert n == len(g[c]) and np.array_equal(mm, m), (i, c)
    ap = ge.ap_from(per, ids, p)
    for k, c in enumerate(F.CATS):
        assert np.allclose(F.Pooled(mine, ids, c).ap(), ap[:, k], atol=1e-12), c
    # a bootstrap draw by weights equals the draw by repeated photos (up to ties between photos)
    rng = np.random.default_rng(0)
    dr = rng.integers(0, len(ids), len(ids))
    a = ge.ap_from(per, [ids[j] for j in dr], p)[:, 0]
    b = F.Pooled(mine, ids, 1).ap(np.bincount(dr, minlength=len(ids)).astype(float))
    assert np.abs(a - b).max() < 2e-3, np.abs(a - b).max()


def test_one_member_is_unchanged():
    """an ensemble of one model gives back that model's predictions (raw scores) and its AP"""
    A = dets_of("swin_t")
    fused = []
    for i in ids:
        H, W = GT.imgs[i]["height"], GT.imgs[i]["width"]
        ph = F.build(H, W, {0: A[i]})
        fused += F.as_coco(i, F.fuse(ph, [0], ph.s.copy(), keep=0.0))
    flat = [d for v in A.values() for d in v]
    key = lambda d: (d["image_id"], d["category_id"], round(d["score"], 9), d["segmentation"]["counts"])
    assert sorted(map(key, fused)) == sorted(map(key, flat))


def test_same_model_twice():
    A = dets_of("uni")
    for i in ids[:8]:
        H, W = GT.imgs[i]["height"], GT.imgs[i]["width"]
        ph = F.build(H, W, {0: A[i], 1: A[i]})
        one = F.build(H, W, {0: A[i]})
        f2, f1 = F.fuse(ph, [0, 1], ph.s.copy(), keep=0.0), F.fuse(one, [0], one.s.copy(), keep=0.0)
        for c in F.CATS:
            # every detection finds a copy of itself (or of an equally good duplicate of the same object): the same scores come out
            a, b = np.array([x[0] for x in f2[c]]), np.array([x[0] for x in f1[c]])
            assert len(a) >= len(b) * 0.9 and abs(a.max(initial=0) - b.max(initial=0)) < 1e-9


def test_order_of_members_does_not_matter():
    A, B, D = dets_of("hibou_l"), dets_of("maskrcnn"), dets_of("yolo_p00")
    for i in ids[:10]:
        H, W = GT.imgs[i]["height"], GT.imgs[i]["width"]
        x = F.build(H, W, {0: A[i], 1: B[i], 2: D[i]})
        y = F.build(H, W, {2: D[i], 0: A[i], 1: B[i]})
        fx, fy = F.fuse(x, [0, 1, 2], x.s.copy()), F.fuse(y, [2, 1, 0], y.s.copy())
        for c in F.CATS:
            kx = sorted((round(a[0], 9), a[1]["counts"]) for a in fx[c])
            ky = sorted((round(a[0], 9), a[1]["counts"]) for a in fy[c])
            assert kx == ky, (i, c)


def test_vote_and_score():
    """three discs: the outline is the weighted majority, the score the mean over ALL members (absent = 0)"""
    a, b, c = blob(120, 120, 50, 50, 20), blob(120, 120, 52, 50, 20), blob(120, 120, 51, 53, 20)
    ph = F.build(120, 120, {0: [det(a, .9)], 1: [det(b, .6)], 2: [det(c, .4)], 3: []})
    f = F.fuse(ph, [0, 1, 2, 3], ph.s.copy())
    assert len(f[1]) == 1 and abs(f[1][0][0] - (.9 + .6 + .4) / 4) < 1e-9
    want = ((.9 * a + .6 * b + .4 * c) >= .95)                                  # no ties at one half
    assert np.array_equal(mu.decode(f[1][0][1]).astype(bool), want)
    # two members only: the outline of the better-scored one
    ph = F.build(120, 120, {0: [det(a, .9)], 1: [det(b, .6)]})
    assert np.array_equal(mu.decode(F.fuse(ph, [0, 1], ph.s.copy())[1][0][1]), a)
    # far apart or another class: two objects
    ph = F.build(120, 120, {0: [det(a, .9)], 1: [det(blob(120, 120, 95, 95, 18), .6), det(a, .5, cat=2)]})
    f = F.fuse(ph, [0, 1], ph.s.copy())
    assert len(f[1]) == 2 and len(f[2]) == 1 and abs(f[1][0][0] - .45) < 1e-9


def test_calibration():
    rng = np.random.default_rng(1)
    s = rng.random(4000)
    t = (rng.random(4000) < s ** 2).astype(float)                              # true chance = s^2
    m = F.fit_map(s, t)
    q = F.apply_map(m, np.array([.2, .5, .9]))
    assert np.all(np.abs(q - np.array([.04, .25, .81])) < .08)
    g = F.apply_map(m, np.linspace(0, 1, 500))
    assert np.all(np.diff(g) > 0)                                              # strictly rising: the order of a member's detections never changes
    o = np.argsort(-s)
    assert np.array_equal(o, np.argsort(-F.apply_map(m, s)))


def test_targets():
    g = {1: [F.enc(det(blob(100, 100, 50, 50, 20), 1)["segmentation"])], 2: []}
    d = [det(blob(100, 100, 50, 50, 20), .9), det(blob(100, 100, 51, 50, 20), .8), det(blob(100, 100, 20, 20, 8), .7), det(blob(100, 100, 50, 50, 20), .6, cat=2)]
    t = F.targets(d, g)
    assert t[0] == 1 and t[1] == 0 and t[2] == 0 and t[3] == 0                 # right at all thresholds; duplicate; nothing there; wrong class


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            with contextlib.redirect_stdout(io.StringIO()):
                f()
            print("ok ", n, flush=True)
