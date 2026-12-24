"""Geometry of the canvas: no stretch, no crop, exact coordinate maps.  python src/models/dino_yolo_sam/tests/test_canvas.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
import canvas as C  # noqa: E402


def test_plan_keeps_aspect_and_fills_long_side():
    for w, h in ((2048, 1536), (1536, 2048), (9256, 9376), (708, 600), (1812, 1812), (6281, 1503), (333, 1000)):
        p = C.plan(w, h, 1024)
        assert max(p["new_w"], p["new_h"]) == 1024, (w, h, p)
        assert abs(p["new_w"] / p["new_h"] - w / h) < 1.5 / min(p["new_w"], p["new_h"]) * (w / h), (w, h, p)
        assert abs(p["sx"] - p["sy"]) / p["sx"] < 1 / min(p["new_w"], p["new_h"]), "one scale factor up to rounding"
        assert 0 <= p["left"] and p["left"] + p["new_w"] <= 1024 and 0 <= p["top"] and p["top"] + p["new_h"] <= 1024
        assert abs((1024 - p["new_w"]) - 2 * p["left"]) <= 1 and abs((1024 - p["new_h"]) - 2 * p["top"]) <= 1, "centred"


def test_plan_without_upscaling_never_enlarges():
    p = C.plan(708, 600, 1024, upscale=False)
    assert (p["new_w"], p["new_h"]) == (708, 600) and p["scale"] == 1.0
    q = C.plan(708, 600, 1024, upscale=True)
    assert q["new_w"] == 1024 and q["scale"] > 1


def test_canvas_holds_the_whole_image_and_one_padding_colour():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (300, 500, 3), dtype=np.uint8)
    p = C.plan(500, 300, 256)
    small = C.resize(img, p)
    out = C.to_canvas(small, p, (10, 20, 30))
    x1, y1, x2, y2 = C.image_region(p)
    assert out.shape == (256, 256, 3)
    assert (out[y1:y2, x1:x2] == small).all(), "nothing cropped: the resized image is there completely"
    pad = np.ones((256, 256), bool)
    pad[y1:y2, x1:x2] = False
    assert (out[pad] == (10, 20, 30)).all()


def test_polygon_maps_are_exact_inverses():
    p = C.plan(2111, 2550, 1024)
    xy = np.array([[0.1, 0.2], [0.9, 0.25], [0.5, 0.99], [0.0, 0.0], [1.0, 1.0]])
    cn = C.norm_to_canvas_norm(xy, p)
    assert (cn >= 0).all() and (cn <= 1).all()
    back = C.canvas_to_original(cn * 1024, p)
    assert np.abs(back - xy * [2111, 2550]).max() < 1e-9
    assert np.abs(C.original_to_canvas(back, p) - cn * 1024).max() < 1e-9
    # corners of the image land on the corners of the image region
    x1, y1, x2, y2 = C.image_region(p)
    assert np.allclose(C.original_to_canvas([[0, 0], [2111, 2550]], p), [[x1, y1], [x2, y2]])


def test_shape_is_not_distorted():
    """A circle in the original stays a circle on the canvas (the first version stretched to 1024x768)."""
    p = C.plan(3000, 1000, 1024)
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    circ = np.stack([1500 + 300 * np.cos(t), 500 + 300 * np.sin(t)], 1)
    c = C.original_to_canvas(circ, p)
    wx, wy = np.ptp(c[:, 0]), np.ptp(c[:, 1])
    assert abs(wx / wy - 1) < 0.005, (wx, wy)


def test_mask_back_projection_round_trip():
    p = C.plan(1800, 1200, 1024)
    orig = np.zeros((1200, 1800), np.uint8)
    cv2.ellipse(orig, (900, 600), (400, 250), 20, 0, 360, 1, -1)
    small = cv2.resize(orig, (p["new_w"], p["new_h"]), interpolation=cv2.INTER_AREA)
    can = np.zeros((1024, 1024), bool)
    can[p["top"]:p["top"] + p["new_h"], p["left"]:p["left"] + p["new_w"]] = small > 0
    ys, xs = np.nonzero(can)
    crop = can[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    m, X1, Y1 = C.mask_crop_to_frame(crop, int(xs.min()), int(ys.min()), p, 1800, 1200)
    back = np.zeros((1200, 1800), bool)
    back[Y1:Y1 + m.shape[0], X1:X1 + m.shape[1]] = m
    iou = (back & (orig > 0)).sum() / (back | (orig > 0)).sum()
    assert iou > 0.985, iou


def test_mask_in_the_padding_is_dropped():
    p = C.plan(2048, 1536, 1024)                                    # image rows 128..896
    assert C.mask_crop_to_frame(np.ones((50, 50), bool), 100, 10, p, 2048, 1536) is None
    m, X1, Y1 = C.mask_crop_to_frame(np.ones((100, 50), bool), 100, 100, p, 2048, 1536)   # half in the padding
    assert Y1 == 0 and m.shape[0] == round((200 - 128) * 2) and m.shape[1] == 100


def test_glass_colour_and_fallback():
    img = np.full((100, 100, 3), 120, np.uint8)
    img[:20] = (236, 240, 244)                                      # 20 % glass
    assert tuple(C.glass_color(img)) == (236, 240, 244)
    c, fb = C.pad_color(img, (250, 250, 250))
    assert tuple(c) == (236, 240, 244) and not fb
    dark = np.full((50, 50, 3), 90, np.uint8)
    c, fb = C.pad_color(dark, (250, 250, 250))
    assert tuple(c) == (250, 250, 250) and fb


def test_label_line_round_trip(tmp=Path("/tmp")):
    xy = np.array([[0.123456789, 0.5], [0.9, 0.1], [0.4, 0.95]])
    line = C.yolo_line(1, xy)
    f = Path(__file__).with_name("_tmp_label.txt")
    f.write_text(line + "\n")
    try:
        (c, back), = C.read_yolo_polygons(f)
    finally:
        f.unlink()
    assert c == 1 and np.abs(back - xy).max() < 1e-6


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)}/{len(tests)} tests passed")
