"""Shared helpers of dino_yolo_sam: config, tables, logging, run folders.

This package only READS from src/genest and src/models/yolo (shared code of the other runs; never modified from here).
It follows data protocol v3 and writes to v3 folders only: load_config() refuses anything else."""
import csv
import datetime as _dt
import glob
import hashlib
import json
import os
import socket
import sys
from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parents[1]           # src/models/dino_yolo_sam
SRC = PKG.parents[1]
for p in (str(SRC / "models"), str(SRC), str(PKG), str(PKG / "core")):          # `import genest`, `import yolo` when a script is run by path
    if p not in sys.path:
        sys.path.insert(0, p)

CLASSES = {0: "Crypt", 1: "Gland"}                  # YOLO class ids; COCO category id = class id + 1
ROLES = ("seg_train", "seg_val", "ssl", "extval")
ROLE_DIR = {"seg_train": ("seg", "train"), "seg_val": ("seg", "val"), "ssl": ("ssl", None), "extval": ("extval", None)}


def load_config(path=None):
    """config.yaml of this package. Refused unless it is the v3 configuration with v3 folders."""
    with open(path or PKG / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    want = {"protocol_tables": "/dataset/derived/v3/tables", "native_images": "/dataset/derived/v3/native_yolo/images",
            "native_labels": "/dataset/derived/v3/native_yolo/labels", "val_coco": "/dataset/derived/v3/raw_0.5um/coco/val.json",
            "derived": "/dataset/derived/v3/dino_yolo_sam", "runs": "/runs/dino_yolo_sam/v3", "results": "/results/dino_yolo_sam/v3"}
    bad = [f"paths.{k} = {cfg.get('paths', {}).get(k)}" for k, end in want.items()
           if not str(cfg.get("paths", {}).get(k, "")).rstrip("/").endswith(end)]
    if cfg.get("version") != "v3" or (cfg.get("protocol") or {}).get("name") != "v3" or bad:
        raise SystemExit(f"{path or PKG / 'configs/config.yaml'}: not the v3 configuration of dino_yolo_sam "
                         f"(version {cfg.get('version')}; {'; '.join(bad) or 'paths fit'}). Nothing is read or written.")
    return cfg


def val_all(cfg):
    """Name of the list of ALL validation photos of the protocol (seg_val + extval), e.g. 'v3val245'."""
    return cfg["protocol"]["val_list"]


def cpu_budget(wanted):
    """Number of worker processes: `wanted`, but never more than the CPUs this process may use minus one (a shared
    node gives a job only part of its CPUs; more processes than that only get in each other's way)."""
    try:
        have = len(os.sched_getaffinity(0))
    except AttributeError:
        have = os.cpu_count() or 1
    return max(1, min(int(wanted), have - 1))


def run_first_epoch(cfg, run_dir):
    """First epoch of a training run's checkpoint mean and averaged file: what the run recorded in run_config.yaml (a
    short test sets its own with train.py --avg-first-epoch), else train.avg_first_epoch of the config."""
    rc = Path(run_dir) / "run_config.yaml"
    v = (yaml.safe_load(rc.read_text()) or {}).get("avg_first_epoch") if rc.is_file() else None
    return int(cfg["train"]["avg_first_epoch"] if v is None else v)


def derived(cfg, *parts):
    return Path(cfg["paths"]["derived"]).joinpath(*parts)


def image_path(cfg, uid, role):
    """Canvas image of a uid."""
    top, sub = ROLE_DIR[role]
    return derived(cfg, top, "images", *( [sub] if sub else [] ), f"{uid}.png")


def label_path(cfg, uid, role):
    top, sub = ROLE_DIR[role]
    return derived(cfg, top, "labels", *( [sub] if sub else [] ), f"{uid}.txt")


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, cols=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = cols or list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def manifest(cfg):
    """Manifest rows of the data protocol with its train / val split added ('protocol_split')."""
    t = Path(cfg["paths"]["protocol_tables"])
    sp = {r["uid"]: r["split"] for r in read_csv(t / "split.csv")}
    rows = read_csv(t / "manifest.csv")
    for r in rows:
        r["protocol_split"] = sp[r["uid"]]
    return rows


def original_path(cfg, uid, protocol_split):
    """The original image of a uid (the protocol keeps one link per image in native_yolo/images/<split>/)."""
    hits = glob.glob(str(Path(cfg["paths"]["native_images"]) / protocol_split / f"{uid}.*"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{uid}: {len(hits)} originals in native_yolo/images/{protocol_split}")
    return Path(hits[0])


def native_label_path(cfg, uid, protocol_split):
    return Path(cfg["paths"]["native_labels"]) / protocol_split / f"{uid}.txt"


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


def list_sha256(path):
    """sha256 of a list file's content (names only), for run provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha256():
    """sha256 of every .py / .yaml / .sh file of this package (run provenance)."""
    files = sorted(p for p in PKG.rglob("*") if p.is_file() and p.suffix in {".py", ".yaml", ".sh"}
                   and "__pycache__" not in p.parts and "vendor" not in p.parts)
    return {str(p.relative_to(PKG)): sha256(p) for p in files}


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)


def write_versions(path, modules=("torch", "torchvision", "numpy", "cv2", "ultralytics", "lightly_train", "histomicstk")):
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


def ultralytics_env(cfg):
    """Own Ultralytics settings folder and no network calls (never the other YOLO runs' settings)."""
    d = Path(cfg["paths"]["ultralytics_config"])
    d.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(d))
    os.environ.setdefault("YOLO_OFFLINE", "1")
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")


def md_table(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)
