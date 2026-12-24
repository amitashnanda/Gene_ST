#!/usr/bin/env python
"""YOLO26m-seg P00 on folders of photos (env bench_yolo26; predict_views.py covers the other members). As src/models/yolo/evaluate.py: native input
(long side to 1,024 px, letterbox), duplicate removal at box IoU 0.7, conf 0.001.

  predict_views_yolo.py --dirs <cond1>=<folder> ... --out <folder> [--limit N]      -> <out>/<cond>/yolo_p00.json  (COCO results, image_id)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from genest.config import load_config
    import os
    cfg = load_config()
    os.environ.setdefault("YOLO_CONFIG_DIR", cfg["paths"]["ultralytics_config"])
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    m = yaml.safe_load((ROOT / "src/models/ensemble/configs/members.yaml").read_text())["members"]["yolo_p00"]
    run = ROOT / m["run"]
    from ultralytics import YOLO
    from ultralytics.utils.patches import imread
    from yolo.predict import predict_native
    model = YOLO(str(run / "train" / "weights" / f"{m['weights']['averaged']}.pt"))
    imgsz = int(yaml.safe_load((run / "run_config.yaml").read_text())["settings"].get("imgsz", 1024))
    J = {i["extra"]["uid"]: i for i in json.loads((ROOT / "dataset/derived/v3/raw_0.5um/coco/val.json").read_text())["images"]}
    for pair in a.dirs:
        cond, folder = pair.split("=", 1)
        res, t1 = [], time.time()
        files = sorted(Path(folder).glob("*.png"))[: a.limit]
        for f in files:
            img = imread(str(f))
            h, w = img.shape[:2]
            for d in predict_native(model, img, (h, w), imgsz=imgsz, max_det=300, half=True, device=0, conf=0.001, iou=0.7):
                d.pop("patch", None)
                res.append({**d, "image_id": J[f.stem]["id"]})
        out = Path(a.out) / cond
        out.mkdir(parents=True, exist_ok=True)
        (out / "yolo_p00.json").write_text(json.dumps(res))
        print(f"  {cond}: {len(files)} photos, {len(res)} detections, {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
