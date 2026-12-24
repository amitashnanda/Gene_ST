#!/usr/bin/env python
"""Score a Mask R-CNN run of runs/maskrcnn/v3 on the validation photos (training does this by itself when it ends).

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  PYTHONPATH=src:src/models $PY -m maskrcnn.evaluate --run runs/maskrcnn/v3/<run> --device 0                      best and last
  PYTHONPATH=src:src/models $PY -m maskrcnn.evaluate --run runs/maskrcnn/v3/<run> --checkpoints --devices 0,1,2,3   every saved file
"""
import sys
from pathlib import Path

if __package__ in (None, ""):                       # started as a script: behave like `python -m maskrcnn.evaluate`
    sys.path[:1] = [str(Path(__file__).resolve().parents[2] / "models"), str(Path(__file__).resolve().parents[2])]

from genest.photo.evaluate import main  # noqa: E402
from maskrcnn.model import SPEC  # noqa: E402

if __name__ == "__main__":
    main(SPEC, __doc__)
