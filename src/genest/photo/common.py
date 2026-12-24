"""Settings and small helpers of the whole-photo models (src/models/maskrcnn, src/models/mask2former, src/models/unet)."""
import json
import os
from pathlib import Path

import yaml

from genest.runs import SRC, code_fingerprint, now, set_status, sha256, stamp  # noqa: F401 - used by the other modules
from genest.runs import write_versions as _write_versions

VERSION = "v3"
VARIANTS = ("raw", "reinhard_ihc")                 # image sets (keys of `variants` in src/configs/config_v3.yaml) a run may use
PYTHON_MODULES = ("torch", "torchvision", "transformers", "safetensors", "numpy", "cv2", "pycocotools")


def load_config(package):
    """src/models/<model>/configs/config.yaml as a dict, plus 'name' (the folder name) and 'package'. Refuses run or result folders
    other than runs/<model>/v3 and results/<model>/v3: nothing of this protocol may land in another model's or
    another version's folder."""
    package = Path(package).resolve()
    cfg = yaml.safe_load((package / "configs" / "config.yaml").read_text())
    cfg["name"], cfg["package"] = package.name, str(package)
    for k in ("runs", "results"):
        want = f"/{k}/{package.name}/{VERSION}"
        if not cfg["paths"][k].rstrip("/").endswith(want):
            raise SystemExit(f"{package}/configs/config.yaml: paths.{k} = {cfg['paths'][k]} does not end with {want}")
    return cfg


def data_cfg(cfg):
    """The protocol-v3 data config (src/configs/config_v3.yaml), loaded explicitly: never the environment's default."""
    from genest.config import load_config as load_data_config
    d = load_data_config(cfg["data_config"])
    if not d["paths"]["derived"].rstrip("/").endswith("/dataset/derived/v3"):
        raise SystemExit(f"{cfg['data_config']}: derived folder {d['paths']['derived']} is not dataset/derived/v3")
    return d


def image_root(cfg, variant):
    d = data_cfg(cfg)
    if variant not in VARIANTS:
        raise ValueError(f"image set {variant!r}: the whole-photo models know {VARIANTS}")
    return Path(d["paths"]["derived"]) / d["variants"][variant]


def gt_file(cfg, split):
    """The scoring ground truth: the raw set's COCO file, for every image set (data.py checks that a normalized set
    holds the same photos, ids and outlines)."""
    return image_root(cfg, "raw") / "coco" / f"{split}.json"


def hf_offline(hf_home):
    """Hugging Face cache location; offline, so that a run never downloads anything by itself."""
    os.environ.setdefault("HF_HOME", str(hf_home))
    for k in ("HF_HUB_DISABLE_TELEMETRY", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(k, "1")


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


def code_sha256(cfg):
    """sha256 of every code and settings file a run of this model uses: src/genest (this package included), the
    model's own folder, and the data config."""
    out = code_fingerprint("genest", cfg["name"])
    out[Path(cfg["data_config"]).name] = sha256(cfg["data_config"])
    return out


def write_versions(path, devices):
    """devices: list of GPU ids, or ['cpu', ...]."""
    _write_versions(path, "cpu" if devices[0] == "cpu" else ",".join(devices), modules=PYTHON_MODULES)


def write_json(path, obj):
    """Through a temporary file: a file that exists is complete (a scored weights file is recognized by its
    metrics.json, so half a file must never be left by a process that is cut off)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)
