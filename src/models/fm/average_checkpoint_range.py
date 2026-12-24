#!/usr/bin/env python
"""Average a chosen range of a run's saved epoch files into one weights file (CPU; the same averaging as average_checkpoints.py).

  cd Gene_ST;  <env spatial python> src/models/fm/average_checkpoint_range.py --run runs/fm/v3/<encoder>/<run> --first 20 --last 60

-> <run>/weights/avg_epoch020-060.pt and .json (the files averaged, with their sha256). Used for runs without a validation
set (train.py --train-all), where the range is fixed beforehand: epochs 20 to 60, as for the earlier UNI run. Nothing is trained.
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, data, encoders, stitch, model, engine
from common import load_config, run_folder, sha256  # noqa: E402
from engine import save_atomic

_spec = importlib.util.spec_from_file_location("average_checkpoints", Path(__file__).with_name("average_checkpoints.py"))
average_checkpoints = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(average_checkpoints)
CFG = load_config()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--first", type=int, required=True)
    ap.add_argument("--last", type=int, required=True)
    a = ap.parse_args()
    run = run_folder(CFG, a.run)
    wdir = run / "weights"
    ck = sorted((int(m.group(1)), p) for p in wdir.glob("epoch_*.pt") if (m := re.fullmatch(r"epoch_(\d+)", p.stem)))
    ck = [(e, p) for e, p in ck if a.first <= e <= a.last]
    if len(ck) < 2:
        raise SystemExit(f"{run.name}: fewer than two saved epoch files between {a.first} and {a.last}: {[e for e, _ in ck]}")
    out = wdir / f"avg_epoch{ck[0][0]:03d}-{ck[-1][0]:03d}.pt"
    if out.is_file():
        print("exists, kept:", out)
        return
    keep = {}

    def states():
        for _, p in ck:
            c = torch.load(p, map_location="cpu", weights_only=False)
            keep["settings"], keep["template"] = c.get("settings"), c.get("template")
            yield c["model"]
    model, n = average_checkpoints.average_states(states())
    save_atomic({"model": model, "epoch": None, "settings": keep["settings"], "template": keep["template"], "averaged_from": [p.name for _, p in ck]}, out)
    s = yaml.safe_load((run / "run_config.yaml").read_text())["settings"]
    out.with_suffix(".json").write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "run": str(run), "output": out.name, "output_sha256": sha256(out), "n_files": n,
                                                    "averaged": [{"file": p.name, "epoch": e, "sha256": sha256(p)} for e, p in ck], "tensors": len(model), "train_all": bool(s.get("train_all")),
                                                    "note": "plain mean of the saved (EMA) trained weights over a range fixed beforehand; nothing trained; frozen encoder weights are not in the files"}, indent=1))
    print(out)


if __name__ == "__main__":
    main()
