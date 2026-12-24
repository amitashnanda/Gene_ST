#!/usr/bin/env python
"""One weights file = the mean of a Mask2Former run's saved epoch files (training does this by itself when it ends).

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  PYTHONPATH=src:src/models $PY -m mask2former.average_checkpoints --run runs/mask2former/v3/<run>      -> weights/avg_epoch<a>-<b>.pt
"""
import sys
from pathlib import Path

if __package__ in (None, ""):                       # started as a script: behave like `python -m mask2former.average_checkpoints`
    sys.path[:1] = [str(Path(__file__).resolve().parents[2] / "models"), str(Path(__file__).resolve().parents[2])]

from genest.photo.average import main  # noqa: E402
from mask2former.model import SPEC  # noqa: E402

if __name__ == "__main__":
    main(SPEC, __doc__)
