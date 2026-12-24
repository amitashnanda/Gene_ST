#!/usr/bin/env python
"""Average the weights of a run's saved epoch files into ONE weights file. No training, no GPU.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/average_checkpoints.py --run runs/fm/v3/<encoder>/<run folder> [--first-epoch N] [--redo]
      -> <run>/weights/avg_epoch<first>-<last>.pt  and  .json (the files averaged, with their sha256)
  it is scored like any other weights file:  $PY src/models/fm/evaluate.py --run ... --checkpoints   (or --weights avg_epoch<first>-<last>)

Why: the plain mean of the saved epoch
files gives one model that needs no choice of an epoch on the validation photos. The files averaged are the same ones as
the "mean of the saved checkpoints" of the run's summary: weights/epoch_XXX.pt with XXX >= --first-epoch (default: the
run's own setting avg_first_epoch; 20 for runs that do not have it). train.py runs this when training ends.

What is averaged: every tensor of the files' trained weights (the averaged / EMA weights that training saves), summed
in float64 and stored in the precision of the source files. Nothing is trained; the frozen encoder is not in the files.

LoRA runs: a LoRA layer adds B A to a frozen weight matrix. The mean of several such updates is NOT the product of the
mean B and the mean A. The averaged file therefore holds, for every LoRA layer, the matrices of all K files side by
side: A = [A_1; ...; A_K] and B = [B_1, ..., B_K] / K, so that B A = (B_1 A_1 + ... + B_K A_K) / K exactly. Its rank is
K times the run's rank; InstanceModel.load_trainable takes LoRA matrices of another rank as they are.
"""
import argparse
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

CFG = load_config()
LORA = ("lora_A", "lora_B")


def average_states(states):
    """Mean of several {name: tensor} states that hold the same tensors (an iterable; one state in memory at a time).
    Floating-point tensors are averaged in float64 and returned in their own precision; LoRA matrices are joined (see
    the module text); other tensors are taken from the last state. -> (averaged state, number of states)."""
    total, parts, shapes, last, n = None, None, None, None, 0
    for sd in states:
        is_lora = lambda k: k.rsplit(".", 1)[-1] in LORA  # noqa: E731
        if total is None:
            shapes = {k: tuple(v.shape) for k, v in sd.items()}
            total = {k: v.double().clone() for k, v in sd.items() if v.dtype.is_floating_point and not is_lora(k)}
            parts = {k: [v.clone()] for k, v in sd.items() if is_lora(k)}
        else:
            if {k: tuple(v.shape) for k, v in sd.items()} != shapes:
                raise ValueError("the weights files do not hold the same tensors")
            for k in total:
                total[k] += sd[k].double()
            for k in parts:
                parts[k].append(sd[k].clone())
        last, n = sd, n + 1
    if not n:
        raise ValueError("nothing to average")
    out = {}
    for k, v in last.items():
        if k in total:
            out[k] = (total[k] / n).to(v.dtype)
        elif k in parts:
            if k.endswith("lora_A"):                                  # rank x in: the files' matrices below each other
                out[k] = torch.cat(parts[k], 0)
            else:                                                     # out x rank: beside each other, each divided by K
                out[k] = (torch.cat([b.double() for b in parts[k]], 1) / n).to(v.dtype)
        else:
            out[k] = v.clone()
    return out, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help=f"run folder {CFG['paths']['runs']}/<encoder>/<run>")
    ap.add_argument("--first-epoch", type=int, help="saved epoch files from this epoch on (default: the run's avg_first_epoch, else 20)")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    run = run_folder(CFG, a.run)
    s = yaml.safe_load((run / "run_config.yaml").read_text())["settings"]
    first = a.first_epoch if a.first_epoch is not None else (20 if s.get("avg_first_epoch") is None else int(s["avg_first_epoch"]))
    wdir = run / "weights"
    ck = sorted((int(m.group(1)), p) for p in wdir.glob("epoch_*.pt") if (m := re.fullmatch(r"epoch_(\d+)", p.stem)))
    ck = [(e, p) for e, p in ck if e >= first]
    if len(ck) < 2:
        print(f"{run.name}: fewer than two saved epoch files from epoch {first} on: no averaged file")
        return
    out = wdir / f"avg_epoch{ck[0][0]:03d}-{ck[-1][0]:03d}.pt"
    if out.is_file() and not a.redo:
        print(out)
        return
    keep = {}

    def states():
        for _, p in ck:
            c = torch.load(p, map_location="cpu", weights_only=False)
            keep["settings"], keep["template"] = c.get("settings"), c.get("template")
            yield c["model"]

    model, n = average_states(states())
    lora = sorted(k for k in model if k.endswith("lora_A"))
    save_atomic({"model": model, "epoch": None, "settings": keep["settings"], "template": keep["template"], "averaged_from": [p.name for _, p in ck]}, out)
    info = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "run": str(run), "output": out.name, "output_sha256": sha256(out), "n_files": n,
            "averaged": [{"file": p.name, "epoch": e, "sha256": sha256(p)} for e, p in ck], "tensors": len(model),
            "lora_layers": len(lora), "lora_rank_in_this_file": int(model[lora[0]].shape[0]) if lora else None,
            "note": "plain mean of the saved (EMA) trained weights; nothing trained; frozen encoder weights are not in the files "
                    "(trained encoder blocks are, and are averaged like every other weight)"
                    + ("; LoRA matrices of the files are joined so that the file holds the exact mean of the weight updates" if lora else "")}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(out)


if __name__ == "__main__":
    main()
