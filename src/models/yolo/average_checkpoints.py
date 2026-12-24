#!/usr/bin/env python
"""Average the weights of a run's saved checkpoints into ONE weights file. No training, no GPU.

Why: Ultralytics' weight averaging (EMA) ramps up over 2,000 weight updates. Our runs make about 33
updates per epoch, so every saved file reflects only the last couple of updates, and its H&E crypt score jumps from
epoch to epoch (0.48 to 0.53 within one run). This writes the plain mean of the saved every-10th-epoch files from
--first-epoch on (default 20: the same files as the "mean of the saved checkpoints" of genest/report.py), to see what
the same run scores with weights that are really averaged.

  cd Gene_ST; PY=/path/to/envs/bench_yolo26/bin/python
  PYTHONPATH=src:src/models $PY -m yolo.average_checkpoints --run runs/yolo/v3/<run>
      -> <run>/train/weights/avg_epoch<first>-<last>.pt  and  .json (the files averaged, with their sha256)
  score it like any other weights file:
  PYTHONPATH=src:src/models $PY -m yolo.evaluate --run runs/yolo/v3/<run> --weights avg_epoch21-91 --overlays 0 --no-summary [--iou 0.7]

What is averaged: every floating-point tensor of the saved model's state_dict (the EMA copy that Ultralytics stores),
BatchNorm running mean and variance included, summed in float64 and stored in the precision of the source files.
Integer buffers (BatchNorm counters) are taken from the last file. BatchNorm statistics are NOT re-estimated on
training images, and nothing is trained. The output is an Ultralytics checkpoint without optimizer state.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import torch

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder, e.g. runs/yolo/v3/P00_s0_<stamp>")
    ap.add_argument("--first-epoch", type=int, default=20, help="saved checkpoints from this epoch on (epochN.pt holds epoch N + 1)")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    run = Path(a.run).resolve()
    wdir = run / "train" / "weights"
    ck = sorted(((int(re.fullmatch(r"epoch(\d+)", p.stem).group(1)) + 1, p) for p in wdir.glob("epoch*.pt") if re.fullmatch(r"epoch(\d+)", p.stem)))
    ck = [(e, p) for e, p in ck if e >= a.first_epoch]
    if len(ck) < 2:
        raise SystemExit(f"{wdir}: fewer than two saved checkpoints from epoch {a.first_epoch} on")
    out = wdir / f"avg_epoch{ck[0][0]}-{ck[-1][0]}.pt"
    if out.is_file() and not a.redo:
        print(out)
        return
    total, last, dtypes = None, None, None
    for e, p in ck:
        c = torch.load(p, map_location="cpu", weights_only=False)
        m = c.get("ema") or c["model"]                       # what Ultralytics loads for prediction
        sd = m.state_dict()
        if total is None:
            total = {k: v.double().clone() for k, v in sd.items() if v.dtype.is_floating_point}
            dtypes = {k: v.dtype for k, v in sd.items()}
        else:
            if set(sd) != set(dtypes):
                raise SystemExit(f"{p}: its tensors differ from the first checkpoint's")
            for k in total:
                total[k] += sd[k].double()
        last = c
    model = last.get("ema") or last["model"]
    sd = model.state_dict()
    for k in total:
        sd[k] = (total[k] / len(ck)).to(dtypes[k])
    model.load_state_dict(sd)
    for q in model.parameters():
        q.requires_grad_(False)
    last["ema"], last["model"], last["optimizer"] = model, None, None
    last["epoch"], last["best_fitness"] = -1, None
    last["averaged_from"] = [p.name for _, p in ck]
    tmp = out.with_suffix(".tmp")
    torch.save(last, tmp)
    tmp.rename(out)
    info = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "run": str(run), "output": out.name, "output_sha256": sha256(out), "n_files": len(ck),
            "averaged": [{"file": p.name, "epoch": e, "sha256": sha256(p)} for e, p in ck],
            "tensors_averaged": len(total), "tensors_taken_from_last_file": len(dtypes) - len(total),
            "note": "plain mean of the saved (EMA) weights incl. BatchNorm running statistics; BatchNorm not re-estimated; nothing trained"}
    out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(out)


if __name__ == "__main__":
    main()
