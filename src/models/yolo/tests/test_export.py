#!/usr/bin/env python
"""Unit tests for yolo.export_visium (env bench_yolo26: numpy, cv2, pycocotools, shapely, PIL).
Run: PYTHONNOUSERSITE=1 python src/models/yolo/tests/test_export.py
* 1:1 patches (patch_coords.txt): filling the exported slide polygons gives exactly the exported pixels, which are the
  hole-filled mask + offset; small parts dropped; the fields that the spot analysis reads are present.
* scaled patches (GeneST patch export v3 JSON): slide pixels = the mapped polygons; area ~ patch area x sx x sy.
* overlapping patches: the duplicate is merged into the higher-scoring detection (merged_from).
* the old analysis' spot rule (shapely union of sam_segmentation_wsi, spot disk intersects) runs on the output.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils

SRC = Path(__file__).resolve().parents[3]


def rle(m):
    r = mask_utils.encode(np.asfortranarray(m.astype(np.uint8)))
    r["counts"] = r["counts"].decode("ascii")
    return r


def make_case(tmp, scaled):
    inp = tmp / "patches"
    inp.mkdir()
    H, W = 120, 160
    for name in ("p1.png", "p2.png"):
        cv2.imwrite(str(inp / name), np.full((H, W, 3), 200, np.uint8))
    if scaled:
        for name, x0 in (("p1.png", 1000), ("p2.png", 1000 + 80 * 3)):
            (inp / name.replace(".png", "_coordinates.json")).write_text(json.dumps({
                "crop_in_source_coordinate_space": {"x": x0, "y": 500, "width": W * 3, "height": H * 3},
                "export": {"output_width": W, "output_height": H}, "output_image": f"/x/{name}"}))
    else:
        (inp / "patch_coords.txt").write_text("patch_name xmin ymin xmax ymax width height\n"
                                              f"p1.png 1000 500 {1000 + W} {500 + H} {W} {H}\n"
                                              f"p2.png 1080 500 {1080 + W} {500 + H} {W} {H}\n")
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (100, 60), (30, 20), 0, 0, 360, 1, -1)        # crypt in p1 at x 70..130 -> slide 1070..1130
    cv2.circle(m, (100, 60), 5, 0, -1)                              # a hole (lumen)
    m[5:8, 5:8] = 1                                                 # a 9-px speck (dropped: < min part)
    m2 = np.zeros((H, W), np.uint8)                                 # the same crypt seen from p2 (offset 80 px)
    cv2.ellipse(m2, (20, 60), (30, 20), 0, 0, 360, 1, -1)
    g = np.zeros((H, W), np.uint8)
    cv2.circle(g, (40, 90), 12, 1, -1)                              # a gland in p1
    preds = [{"patch": "p1.png", "category_id": 1, "score": 0.9, "bbox": [70, 40, 60, 40], "segmentation": rle(m)},
             {"patch": "p1.png", "category_id": 2, "score": 0.8, "bbox": [28, 78, 24, 24], "segmentation": rle(g)},
             {"patch": "p1.png", "category_id": 1, "score": 0.1, "bbox": [0, 0, 5, 5], "segmentation": rle(g)},  # below thr
             {"patch": "p2.png", "category_id": 1, "score": 0.7, "bbox": [0, 40, 50, 40], "segmentation": rle(m2)}]
    res = tmp / "result"
    res.mkdir()
    (res / "predictions.json").write_text(json.dumps(preds))
    (res / "run_config.yaml").write_text(yaml.safe_dump({"input": str(inp), "thresholds_best_f1": {"Crypt": 0.3, "Gland": 0.3},
                                                         "exp": "TEST", "weights_sha256": "0" * 64}))
    slide = tmp / "slide.png"
    cv2.imwrite(str(slide), np.zeros((2000, 3000, 3), np.uint8))
    return res, slide, m


def run_export(res, slide):
    r = subprocess.run([sys.executable, "-m", "yolo.export_visium", "--result", str(res), "--slide", str(slide),
                        "--slide-um-per-px", "0.1721", "--min-part-px", "20"], capture_output=True, text=True,
                       env={"PYTHONPATH": f"{SRC}:{SRC / 'models'}", "PYTHONNOUSERSITE": "1", "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads((res / "export" / "all_patches_segmentation.json").read_text())


def test_one_to_one_polygons_pixels_merge_and_schema():
    with tempfile.TemporaryDirectory() as t:
        res, slide, m = make_case(Path(t), scaled=False)
        J = run_export(res, slide)
        assert {"wsi_info", "num_patches", "total_detections", "patches"} <= set(J)
        dets = [d for p in J["patches"] for d in p["detections"]]
        crypts = [d for d in dets if d["class"] == "crypt"]
        assert len(crypts) == 1 and crypts[0]["merged_from"], "duplicate crypt from p2 must be merged into p1's"
        assert len([d for d in dets if d["class"] == "gland"]) == 1 and J["total_detections"] == 2
        d = crypts[0]
        for k in ("detection_id", "class", "confidence", "bbox_original_patch", "bbox_wsi", "sam_segmentation_wsi",
                  "sam_segmentation_original_patch", "pixels_file"):
            assert k in d, k
        assert d["sam_segmentation_wsi"] == d["yolo_segmentation_wsi"] and len(d["sam_segmentation_wsi"]) == 1  # speck dropped
        xy = np.load(res / "export" / d["pixels_file"])["xy"]
        canvas = np.zeros((2000, 3000), np.uint8)
        cv2.fillPoly(canvas, [np.asarray(p, np.int32) for p in d["sam_segmentation_wsi"]], 1)
        ys, xs = np.nonzero(canvas)
        assert set(zip(xs.tolist(), ys.tolist())) == set(map(tuple, xy.tolist())), "fill(polygon) != exported pixels"
        filled = m.copy()
        filled[5:8, 5:8] = 0
        cs, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        ref = np.zeros_like(filled)
        cv2.drawContours(ref, cs, -1, 1, -1)                         # hole filled
        ys2, xs2 = np.nonzero(ref)
        assert set(zip((xs2 + 1000).tolist(), (ys2 + 500).tolist())) == set(map(tuple, xy.tolist()))
        assert d["area_px"] == len(xy) and abs(d["area_um2"] - len(xy) * 0.1721 ** 2) < 0.01
        # the old analysis' spot rule runs on our polygons
        from shapely.geometry import Point, Polygon
        from shapely.ops import unary_union
        region = unary_union([Polygon(p) for p in d["sam_segmentation_wsi"] if len(p) >= 3])
        assert region.intersects(Point(1100, 560).buffer(188.88)) and not region.intersects(Point(2500, 1500).buffer(188.88))


def test_scaled_patches():
    with tempfile.TemporaryDirectory() as t:
        res, slide, m = make_case(Path(t), scaled=True)
        J = run_export(res, slide)
        d = [d for p in J["patches"] for d in p["detections"] if d["class"] == "crypt"][0]
        xy = np.load(res / "export" / d["pixels_file"])["xy"]
        assert abs(len(xy) / (m.sum() * 9) - 1) < 0.08, (len(xy), m.sum() * 9)       # hole filled: a bit larger
        x = np.asarray(d["sam_segmentation_wsi"][0])
        assert x[:, 0].min() >= 1000 + 69 * 3 and x[:, 0].max() <= 1000 + 131 * 3      # mapped by crop.x + u * 3
        assert abs(J["patches"][0]["patch_info"]["wsi_xmax"] - (1000 + 160 * 3)) < 1e-6


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"all {len(tests)} tests passed")
