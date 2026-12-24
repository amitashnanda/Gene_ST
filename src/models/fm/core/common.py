"""Shared helpers of src/models/fm: settings, the protocol-v3 data config, logging and run folders.

src/models/fm only READS from src/genest and src/models/yolo. Its data are protocol v3 (dataset/derived/v3) and nothing else:
`data_cfg()` refuses a data config whose derived folder is not .../dataset/derived/v3."""
import datetime as _dt
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parents[1]            # src/models/fm
SRC = PKG.parents[1]
for p in (str(SRC / "models"), str(SRC), str(PKG), str(PKG / "core")):
    if p not in sys.path:
        sys.path.insert(0, p)

CLASSES = {1: "Crypt", 2: "Gland"}                 # COCO category ids of the ground truth


def load_config(path=None):
    with open(path or PKG / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    for k in ("runs", "results"):
        if not cfg["paths"][k].rstrip("/").endswith("/fm/v3"):
            raise SystemExit(f"src/models/fm/configs/config.yaml: paths.{k} = {cfg['paths'][k]} is not a v3 folder")
    return cfg


def data_cfg(cfg):
    """The protocol-v3 data config (src/configs/config_v3.yaml), loaded explicitly: never the environment's default."""
    from genest.config import load_config as load_data_config
    d = load_data_config(cfg["data_config"])
    if not d["paths"]["derived"].rstrip("/").endswith("/dataset/derived/v3"):
        raise SystemExit(f"{cfg['data_config']}: derived folder {d['paths']['derived']} is not dataset/derived/v3")
    return d


CONTROLS = "controls"                              # folder of the training runs without a foundation-model encoder


def run_group(settings):
    """Folder of a training run below paths.runs: the name of its encoder in config.yaml."""
    return settings.get("encoder") or CONTROLS


def run_folder(cfg, path, option="--run"):
    """The run folder named on the command line, checked: runs/fm/v3/<encoder>/<run>. A path without the
    encoder folder (runs/fm/v3/<run>) is found too."""
    root, run = Path(cfg["paths"]["runs"]).resolve(), Path(path).resolve()
    groups = (*cfg["encoders"], CONTROLS)
    if run.parent == root and not run.is_dir():
        run = next((root / g / run.name for g in groups if (root / g / run.name).is_dir()), run)
    if run.parent.parent != root or run.parent.name not in groups or not run.is_dir():
        raise SystemExit(f"{option} must name a run folder {root}/<encoder>/<run>; this is not one: {run}")
    return run


def hf_env(cfg, offline=True):
    """Hugging Face cache location; offline by default so that a run never downloads anything by itself."""
    os.environ.setdefault("HF_HOME", cfg["paths"]["hf_home"])
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def stamp():
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def now():
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class Log:
    """print + append to a file, with a timestamp."""

    def __init__(self, path=None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg):
        line = f"[{now()}] {msg}"
        print(line, flush=True)
        if self.path:
            with open(self.path, "a") as f:
                f.write(line + "\n")


def set_status(run_dir, word):
    (Path(run_dir) / "STATUS").write_text(f"{word} {now()}\n")


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def code_sha256():
    """sha256 of every .py / .yaml / .sh file of src/models/fm (run provenance)."""
    files = sorted(p for p in PKG.rglob("*") if p.is_file() and p.suffix in {".py", ".yaml", ".sh"} and "__pycache__" not in p.parts)
    return {str(p.relative_to(PKG)): sha256(p) for p in files}


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


def write_versions(path, modules=("torch", "torchvision", "timm", "transformers", "numpy", "cv2", "pycocotools")):
    import importlib
    import platform
    lines = [f"date {now()}", f"host {socket.gethostname()}", f"slurm_job {os.environ.get('SLURM_JOB_ID', '-')}",
             f"python {platform.python_version()} ({sys.executable})"]
    for m in modules:
        try:
            lines.append(f"{m} {getattr(importlib.import_module(m), '__version__', '?')}")
        except Exception:  # noqa: BLE001 - a module that is absent in this env is simply not listed
            pass
    Path(path).write_text("\n".join(lines) + "\n")


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)
