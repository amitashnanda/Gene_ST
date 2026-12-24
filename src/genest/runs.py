"""Run-folder helpers shared by every model (runs/<model>/<EXP>_<stamp>/).

A run folder holds run information only: STATUS, run.log, console.log, run_config.yaml (settings and provenance),
versions.txt, the framework's own output and evaluation results. No code is copied into it: run_config.yaml records
the sha256 of every code file instead (`code_fingerprint`), plus the sha256 of the data lists and weights used.
"""
import datetime as dt
import hashlib
import importlib
import os
import platform
import subprocess
import sys
from pathlib import Path

import yaml

SRC = Path(__file__).resolve().parents[1]          # Gene_ST/src


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def stamp():
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


class RunLog:
    """Print and append to <run>/run.log (milestones only; framework progress goes to console.log)."""

    def __init__(self, run_dir):
        self.path = Path(run_dir) / "run.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *msg):
        line = f"[{now()}] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def set_status(run_dir, word):
    """<run>/STATUS = 'WORD date time'. Words: RUNNING, EVALUATING, DONE, FAILED, FAILED_EVAL, STOPPED."""
    (Path(run_dir) / "STATUS").write_text(f"{word} {now()}\n")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def code_fingerprint(*packages):
    """sha256 of src/configs/config_v3.yaml and every .py/.yaml/.sh file of the given packages of src/ or src/models/ (e.g. 'genest', 'yolo')."""
    files = [SRC / "configs" / "config_v3.yaml"]
    for pkg in packages:
        files += sorted(p for p in (SRC / pkg if (SRC / pkg).is_dir() else SRC / "models" / pkg).rglob("*")
                        if p.is_file() and p.suffix in {".py", ".yaml", ".sh"} and "__pycache__" not in p.parts)
    return {str(p.relative_to(SRC)): sha256(p) for p in files}


def list_path(data, split):
    """Path of the image list of `split` in an Ultralytics-style data dict (relative entries are under data['path'])."""
    p = Path(data[split])
    return p if p.is_absolute() else Path(data["path"]) / p


def read_list(data_yaml, split):
    d = yaml.safe_load(Path(data_yaml).read_text())
    return [x for x in list_path(d, split).read_text().split() if x]


def data_fingerprint(data_yaml, derived_dir=None):
    """sha256 and sizes of a data.yaml and its train/val lists (+ the split table)."""
    d = yaml.safe_load(Path(data_yaml).read_text())
    info = {"data_yaml": str(data_yaml), "data_yaml_sha256": sha256(data_yaml)}
    for split in ("train", "val"):
        p = list_path(d, split)
        lines = [x for x in p.read_text().split() if x]
        info[split] = {"list": str(p), "sha256": sha256(p), "entries": len(lines), "unique_images": len(set(lines))}
    if derived_dir:
        split_csv = Path(derived_dir) / "tables" / "split.csv"
        if split_csv.is_file():
            info["split_csv_sha256"] = sha256(split_csv)
    return info


def write_versions(path, gpus, modules=("torch", "torchvision", "numpy", "cv2")):
    """Host, Slurm job, Python, package versions and the GPUs used (nvidia-smi; does not initialise CUDA)."""
    lines = [f"date {now()}", f"host {platform.node()}", f"slurm_job {os.environ.get('SLURM_JOB_ID', '-')}",
             f"python {sys.version.split()[0]} ({sys.executable})"]
    for name in modules:
        try:
            m = importlib.import_module(name)
            extra = f" (CUDA {m.version.cuda})" if name == "torch" else ""
            lines.append(f"{name} {getattr(m, '__version__', '?')}{extra}")
        except Exception as exc:  # noqa: BLE001
            lines.append(f"{name} not importable ({exc.__class__.__name__})")
    gpu = "cpu"
    if gpus != "cpu":
        q = subprocess.run(["nvidia-smi", "-i", gpus, "--query-gpu=index,name,memory.total,driver_version",
                            "--format=csv,noheader"], capture_output=True, text=True)
        gpu = (q.stdout or q.stderr).strip()
    Path(path).write_text("\n".join(lines + ["gpus:", gpu]) + "\n")
