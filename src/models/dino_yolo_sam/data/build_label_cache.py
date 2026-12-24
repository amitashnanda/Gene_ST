#!/usr/bin/env python
"""Pre-build the Ultralytics label caches of the real lists, so the first training runs (possibly two arms at once)
only read them, and no cache of a smoke run is left behind.

  /path/to/envs/bench_yolo26/bin/python src/models/dino_yolo_sam/data/build_label_cache.py      (CPU, ~1 min)

Also a check: Ultralytics must accept every label file (no corrupt or empty entries) of data.yaml and of the data file
of all validation photos (v3: data_v3val245.yaml). Caches land next to the labels (seg/labels/train.cache,
seg/labels/val.cache, extval/labels.cache). `--help` only prints this text.
"""
import argparse
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))              # common, canvas, reinhard_old
from common import derived, load_config, ultralytics_env, val_all  # noqa: E402

CFG = load_config()
ultralytics_env(CFG)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    from ultralytics.cfg import DEFAULT_CFG, get_cfg
    from ultralytics.data import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    hyp = get_cfg(DEFAULT_CFG, {"task": "segment"})
    bad = 0
    for yaml_name, splits in (("data.yaml", ("train", "val")), (f"data_{val_all(CFG)}.yaml", ("val",))):
        data = check_det_dataset(str(derived(CFG, yaml_name)))
        for split in splits:
            t0 = time.time()
            ds = YOLODataset(img_path=data[split], imgsz=CFG["canvas"]["size"], batch_size=2, augment=False, hyp=hyp,
                             rect=False, cache=False, single_cls=False, stride=32, pad=0.0, prefix="", task="segment",
                             classes=None, data=data)
            n_files = len(open(data[split]).read().split())
            n_obj = sum(len(lb["cls"]) for lb in ds.labels)
            empty = sum(len(lb["cls"]) == 0 for lb in ds.labels)
            ok = len(ds.labels) == n_files and empty == 0
            bad += not ok
            print(f"{'OK  ' if ok else 'FAIL'} {yaml_name} {split}: {len(ds.labels)}/{n_files} images accepted, {n_obj} objects, "
                  f"{empty} images without objects, {time.time() - t0:.0f} s", flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
