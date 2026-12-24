"""Average the weights of a whole-photo run's saved epoch files into ONE weights file. No training, no GPU.
Started through a model folder's own average_checkpoints.py (`python -m maskrcnn.average_checkpoints --run <run>`).

  --run runs/<model>/v3/<run folder> [--first-epoch 20]
      -> <run>/weights/avg_epoch<first>-<last>.pt  and  .json (the files averaged, with their sha256)
  it is scored like any other weights file (evaluate.py --checkpoints, or --weights avg_epoch<first>-<last>).

Why: the plain mean of the saved epoch
files gives one model that needs no choice of an epoch on the validation photos. The files averaged are the same ones
as the "mean of the saved checkpoints" of genest/report.py: weights/epoch_XXX.pt with XXX >= --first-epoch.

What is averaged: every tensor of the files' trained weights (the averaged / EMA weights that training saves), summed
in float64 and stored in the precision of the source files. Nothing is trained. Weights that a run does not train are
not in its files and stay what the model is built with (the batch-normalization statistics of Mask R-CNN and of the
U-Net encoder, which are fixed during training). Training runs this when it ends.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch

from .common import sha256
from .engine import save_atomic


def average_states(states):
    """Mean of several {name: tensor} states with the same names and shapes (an iterable; one state in memory at a
    time). Floating-point tensors are averaged in float64 and returned in their own precision; other tensors are
    taken from the last state. -> (averaged state, number of states)."""
    total, shapes, last, n = None, None, None, 0
    for sd in states:
        if total is None:
            total = {k: v.double().clone() for k, v in sd.items() if v.dtype.is_floating_point}
            shapes = {k: tuple(v.shape) for k, v in sd.items()}
        else:
            if {k: tuple(v.shape) for k, v in sd.items()} != shapes:
                raise ValueError("the weights files do not hold the same tensors")
            for k in total:
                total[k] += sd[k].double()
        last, n = sd, n + 1
    if not n:
        raise ValueError("nothing to average")
    return {k: (total[k] / n).to(v.dtype) if k in total else v.clone() for k, v in last.items()}, n


def main(spec, doc=None):
    cfg = spec.cfg
    ap = argparse.ArgumentParser(description=(doc or "") + "\n\n" + __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help=f"run folder directly below {cfg['paths']['runs']}")
    ap.add_argument("--first-epoch", type=int, default=cfg["defaults"]["avg_first_epoch"], help="saved epoch files from this epoch on")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    run = Path(a.run).resolve()
    if run.parent != Path(cfg["paths"]["runs"]).resolve():
        raise SystemExit(f"--run must name a run folder directly below {cfg['paths']['runs']}")
    wdir = run / "weights"
    ck = sorted((int(m.group(1)), p) for p in wdir.glob("epoch_*.pt") if (m := re.fullmatch(r"epoch_(\d+)", p.stem)))
    ck = [(e, p) for e, p in ck if e >= a.first_epoch]
    if len(ck) < 2:
        print(f"{run.name}: fewer than two saved epoch files from epoch {a.first_epoch} on: no averaged file")
        return
    out = wdir / f"avg_epoch{ck[0][0]:03d}-{ck[-1][0]:03d}.pt"
    if out.is_file() and not a.redo:
        print(out)
        return
    last = {}

    def states():
        for _, p in ck:
            c = torch.load(p, map_location="cpu", weights_only=False)
            last["settings"] = c.get("settings")
            yield c["model"]

    model, n = average_states(states())
    save_atomic({"model": model, "epoch": None, "settings": last["settings"], "averaged_from": [p.name for _, p in ck]}, out)
    info = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "run": str(run), "output": out.name, "output_sha256": sha256(out), "n_files": n,
            "averaged": [{"file": p.name, "epoch": e, "sha256": sha256(p)} for e, p in ck], "tensors": len(model),
            "note": "plain mean of the saved (EMA) trained weights; nothing trained; weights the run does not train are not in the files"}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(out)
