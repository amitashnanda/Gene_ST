#!/usr/bin/env python
"""Train Mask R-CNN ResNet-50-FPN v2 on whole photos of protocol v3. Settings: src/models/maskrcnn/configs/config.yaml.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  bash src/models/maskrcnn/scripts/run.sh 0,1,2,3 --tag s0 --seed 0            the benchmark run: IHC-normalized photos, four GPUs, detached
  PYTHONPATH=src:src/models $PY -m maskrcnn.train --devices 0,1,2,3 --tag s0 --seed 0          the same in the foreground
  PYTHONPATH=src:src/models $PY -m maskrcnn.train --resume runs/maskrcnn/v3/<run> --devices 0,1,2,3   continue from weights/last.pt
  PYTHONPATH=src:src/models $PY -m maskrcnn.train --finish runs/maskrcnn/v3/<run> --devices 0,1,2,3   only the scoring that is missing
  PYTHONPATH=src:src/models $PY -m maskrcnn.train --device cpu --overfit 8 --epochs 3 --val-every 1 --workers 2   wiring test without a GPU
"""
import sys
from pathlib import Path

if __package__ in (None, ""):                       # started as a script: behave like `python -m maskrcnn.train`
    sys.path[:1] = [str(Path(__file__).resolve().parents[2] / "models"), str(Path(__file__).resolve().parents[2])]

from genest.photo.train import main  # noqa: E402
from maskrcnn.model import SPEC  # noqa: E402

if __name__ == "__main__":
    main(SPEC, __doc__)
