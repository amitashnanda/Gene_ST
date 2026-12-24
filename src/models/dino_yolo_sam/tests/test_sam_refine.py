"""SAM refinement logic without SAM: prompts, cleaning and the acceptance rule.
python src/models/dino_yolo_sam/tests/test_sam_refine.py   (env bench_yolo26 or spatial; no weights needed)"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
import sam_refine as S  # noqa: E402
from common import load_config  # noqa: E402

CFG = load_config()


class FakeMasks:
    def __init__(self, m):
        import torch
        self.data = torch.from_numpy(m[None])


class FakeResult:
    def __init__(self, m):
        self.masks = FakeMasks(m)


class FakeSam:
    """Returns a prepared answer and records the prompts."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def predict(self, img, bboxes=None, points=None, labels=None, **kw):
        self.calls.append({"shape": img.shape, "bboxes": bboxes, "points": points, "labels": labels})
        return [FakeResult(self.answer(img, bboxes, points, labels))]


def refiner(answer):
    r = S.SamRefiner.__new__(S.SamRefiner)
    r.s, r.device, r.sam, r.path = dict(CFG["sam"]), "cpu", FakeSam(answer), Path("fake.pt")
    return r


def ellipse(h, w, c, axes):
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, c, axes, 0, 0, 360, 1, -1)
    return m.astype(bool)


def det(mask_full, score=0.9):
    t = S.tight(mask_full, 0, 0)
    return {"mask": t[0], "x1": t[1], "y1": t[2], "score": score, "cls": 0}


def full(d, shape):
    m = np.zeros(shape, bool)
    h, w = d["mask"].shape
    m[d["y1"]:d["y1"] + h, d["x1"]:d["x1"] + w] = d["mask"]
    return m


def test_helpers():
    m = ellipse(100, 100, (50, 50), (30, 20))
    x, y = S.interior_point(m)
    assert m[y, x] and abs(x - 50) <= 2 and abs(y - 50) <= 2
    ring = m & ~ellipse(100, 100, (50, 50), (10, 6))
    assert (S.fill_holes(ring) == m).all()
    two = m | ellipse(100, 100, (90, 90), (5, 5))
    assert (S.main_component(two, m) == m).all()


def test_agreeing_sam_mask_is_used_and_mapped_back():
    img = np.zeros((600, 800, 3), np.uint8)
    yolo = ellipse(600, 800, (400, 300), (100, 60))
    better = ellipse(600, 800, (400, 300), (103, 62))                 # slightly larger, same object (IoU ~0.94)
    box = {}

    def answer(crop, bboxes, points, labels):
        box["w"] = crop.shape
        return better[box["y1"]:box["y1"] + crop.shape[0], box["x1"]:box["x1"] + crop.shape[1]]

    r = refiner(answer)
    d = det(yolo)
    box["x1"], box["y1"], _, _ = r.window(d["x1"], d["y1"], d["mask"].shape[1], d["mask"].shape[0], 800, 600)
    out = r.apply(r.refine(img, [d]))[0]
    assert out["sam"]["used"] and out["sam"]["iou"] > 0.85 and "sam_mask" not in out
    assert (full(out, (600, 800)) == better).all(), "the accepted mask is returned in original pixels"
    call = r.sam.calls[0]
    assert call["labels"] == [[1]] and len(call["bboxes"][0]) == 4
    px, py = call["points"][0][0]
    assert yolo[py + box["y1"], px + box["x1"]], "the positive point lies inside the YOLO mask"


def test_disagreeing_sam_mask_is_rejected():
    img = np.zeros((600, 800, 3), np.uint8)
    yolo = ellipse(600, 800, (400, 300), (100, 60))
    for wrong in (ellipse(600, 800, (400, 300), (30, 20)),            # much smaller (the old failure: shrunken crypts)
                  ellipse(600, 800, (400, 300), (260, 200)),          # leaked into the surroundings
                  np.zeros((600, 800), bool)):                         # nothing
        box = {}

        def answer(crop, bboxes, points, labels, wrong=wrong):
            return wrong[box["y1"]:box["y1"] + crop.shape[0], box["x1"]:box["x1"] + crop.shape[1]]

        r = refiner(answer)
        d = det(yolo)
        box["x1"], box["y1"], _, _ = r.window(d["x1"], d["y1"], d["mask"].shape[1], d["mask"].shape[0], 800, 600)
        out = r.apply(r.refine(img, [d]))[0]
        assert not out["sam"]["used"]
        assert (full(out, (600, 800)) == yolo).all(), "the YOLO mask is kept"


def test_neighbours_become_negative_points_and_low_scores_are_skipped():
    img = np.zeros((600, 800, 3), np.uint8)
    a, b = ellipse(600, 800, (300, 300), (60, 40)), ellipse(600, 800, (420, 300), (50, 40))
    far = ellipse(600, 800, (750, 550), (20, 20))
    r = refiner(lambda crop, *_: np.zeros(crop.shape[:2], bool))
    r.refine(img, [det(a), det(b), det(far, score=0.05)], min_score=0.2)
    assert len(r.sam.calls) == 2, "the low-score detection is not sent to SAM"
    assert r.sam.calls[0]["labels"][0][0] == 1 and 0 in r.sam.calls[0]["labels"][0], "the neighbour is a negative point"
    assert len(r.sam.calls[0]["points"][0]) == len(r.sam.calls[0]["labels"][0])


def test_large_crops_are_shrunk_for_sam_and_restored():
    img = np.zeros((6000, 6000, 3), np.uint8)
    yolo = ellipse(6000, 6000, (3000, 3000), (2000, 1500))
    seen = {}

    def answer(crop, bboxes, points, labels):
        seen["shape"] = crop.shape
        m = np.zeros(crop.shape[:2], np.uint8)
        f = crop.shape[1] / seen["w"]
        cv2.ellipse(m, (round((3000 - seen["x1"]) * f), round((3000 - seen["y1"]) * f)), (round(2000 * f), round(1500 * f)), 0, 0, 360, 1, -1)
        return m.astype(bool)

    r = refiner(answer)
    d = det(yolo)
    x1, y1, x2, y2 = r.window(d["x1"], d["y1"], d["mask"].shape[1], d["mask"].shape[0], 6000, 6000)
    seen.update(x1=x1, y1=y1, w=x2 - x1)
    out = r.apply(r.refine(img, [d]))[0]
    assert max(seen["shape"][:2]) <= r.s["max_crop"]
    got = full(out, (6000, 6000))
    assert out["sam"]["used"] and (got & yolo).sum() / (got | yolo).sum() > 0.98


def test_acceptance_level_is_a_choice_made_after_one_sam_pass():
    img = np.zeros((600, 800, 3), np.uint8)
    yolo = ellipse(600, 800, (400, 300), (100, 60))
    looser = ellipse(600, 800, (400, 300), (118, 70))                 # IoU with the YOLO mask ~0.73
    box = {}

    def answer(crop, *_):
        return looser[box["y1"]:box["y1"] + crop.shape[0], box["x1"]:box["x1"] + crop.shape[1]]

    r = refiner(answer)
    d = det(yolo)
    box["x1"], box["y1"], _, _ = r.window(d["x1"], d["y1"], d["mask"].shape[1], d["mask"].shape[0], 800, 600)
    refined = r.refine(img, [d])
    assert len(r.sam.calls) == 1 and 0.65 < refined[0]["sam"]["iou"] < 0.8
    strict, loose = r.apply(refined, 0.8, (0.8, 1.25))[0], r.apply(refined, 0.6, (0.6, 1 / 0.6))[0]
    assert not strict["sam"]["used"] and (full(strict, (600, 800)) == yolo).all()
    assert loose["sam"]["used"] and (full(loose, (600, 800)) == looser).all()
    assert len(r.sam.calls) == 1, "no second SAM pass"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)}/{len(tests)} tests passed")
