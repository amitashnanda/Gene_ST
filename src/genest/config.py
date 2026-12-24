"""Project configuration and run logging."""
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    # the environment variable GENEST_CONFIG selects another settings file
    path = Path(path or os.environ.get("GENEST_CONFIG") or ROOT / "src" / "configs" / "config_v3.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path)
    return cfg


def derived(cfg, *parts):
    return Path(cfg["paths"]["derived"]).joinpath(*parts)


class Log:
    """Print to stdout and append to a log file (dataset/derived/logs/<name>_<stamp>.log)."""

    def __init__(self, cfg, name):
        self.path = derived(cfg, "logs", f"{name}_{dt.datetime.now():%Y%m%d_%H%M%S}.log")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self("command: " + " ".join(sys.argv))
        self(f"config: {cfg['_path']} (sha256 {file_sha256(cfg['_path'])[:12]})")

    def __call__(self, *msg):
        line = f"[{dt.datetime.now():%H:%M:%S}] " + " ".join(str(m) for m in msg)
        print(line, flush=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
