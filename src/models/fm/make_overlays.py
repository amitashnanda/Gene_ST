#!/usr/bin/env python
"""Overlay pictures of a src/models/fm run for any scored weights, from the stored predictions (CPU; nothing is predicted).

evaluate.py makes them for best and last only. This script makes the same pictures, with the same function and settings
(yolo.evaluate.save_overlays: per domain the validation photos with the most annotated crypts, annotation left, predictions at
the weights' best-F1 thresholds right), for other weights, e.g. the averaged ones.

  cd Gene_ST;  env -u PYTHONPATH PYTHONNOUSERSITE=1 /path/to/envs/spatial/bin/python src/models/fm/make_overlays.py \\
      --run runs/fm/v3/hibou_l/hibou_l_t448_um0.5+1_mask2former_s0_20261121_011948 --weights avg_epoch020-070

  ... --weights avg_epoch020-070 --all --redo --workers 16        every validation photo, not only 3 per domain

Writes <run>/eval/<weights>/overlays/<domain>_<uid>.jpg; a line in <run>/eval/evaluate.log. An existing overlays folder is
left alone unless --redo."""
import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, data, encoders, stitch, model, engine
from common import Log, load_config, run_folder  # noqa: E402
from data import WholeImages
from engine import gt_file
from genest import evaluation as ge
from yolo.evaluate import save_overlays

CFG = load_config()
G = {}                                                                      # shared with the worker processes (fork)


def part(chunk):
    """Overlays of a share of the photos (every photo of its domains: per_domain is above any domain's size)."""
    gt, dets, root, out, thr = G["gt"], G["dets"], G["root"], G["out"], G["thr"]
    save_overlays(gt, dets, chunk, lambda i: root / gt.imgs[i]["file_name"], out, thr, per_domain=10 ** 6)
    return len(chunk)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--weights", nargs="+", required=True, help="names of scored weights (folders under <run>/eval with predictions_val.json)")
    ap.add_argument("--per-domain", type=int, default=3, help="photos per domain (evaluate.py: 3)")
    ap.add_argument("--all", action="store_true", help="every validation photo instead of --per-domain photos per domain")
    ap.add_argument("--workers", type=int, default=8, help="processes for --all")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    run_dir = run_folder(CFG, a.run)
    s = yaml.safe_load((run_dir / "run_config.yaml").read_text())["settings"]
    variant = s.get("variant", "raw")
    ds = WholeImages(CFG, "val", variant=variant)                          # the photos the run was scored on (as evaluate.py)
    gt = ge.load_gt(gt_file(CFG, "val"))
    ids = [ds.meta(i)["id"] for i in range(len(ds))]
    log = Log(run_dir / "eval" / "evaluate.log")
    for name in a.weights:
        out = run_dir / "eval" / name
        if (out / "overlays").is_dir() and not a.redo:
            log(f"{name}: overlays exist, left alone (make_overlays.py; --redo to write them again)")
            continue
        thr = json.loads((out / "metrics.json").read_text())["best_f1_threshold"]
        dets = json.loads((out / "predictions_val.json").read_text())
        if a.all:                                                           # the same function on every photo, shared out over processes
            G.update(gt=gt, dets=dets, root=ds.root, out=out / "overlays", thr=thr)
            chunks = [ids[i::a.workers] for i in range(a.workers)]
            with get_context("fork").Pool(a.workers) as pool:
                n = sum(pool.map(part, chunks))
            log(f"{name}: overlays of all {n} validation photos written to {out / 'overlays'} (make_overlays.py --all, image set {variant}, thresholds {thr})")
        else:
            save_overlays(gt, dets, ids, lambda i: ds.root / gt.imgs[i]["file_name"], out / "overlays", thr, per_domain=a.per_domain)
            log(f"{name}: overlays written to {out / 'overlays'} (make_overlays.py, image set {variant}, thresholds {thr})")


if __name__ == "__main__":
    main()
