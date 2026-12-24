"""The Visium patch sets (patch_sets.yaml): where a set's patches, annotation and normalized copies lie."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "dataset" / "inference_dataset"
COPIES = ROOT / "dataset" / "derived" / "v3" / "inference"                          # reinhard_ihc / reinhard_he copies (normalize_patches.py)
CANVASES = ROOT / "dataset" / "derived" / "v3" / "dino_yolo_sam" / "inference"      # canvases of the DINO arms (prepare_patches.py)
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
SETS = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "patch_sets.yaml").read_text())["sets"]


def patches(name):
    return DATA / SETS[name]["patches"]


def copies(name, target):
    """Folder of the colour-mapped copies of a set: target reinhard_ihc or reinhard_he."""
    return COPIES / target / SETS[name]["patches"]


def canvases(name):
    return CANVASES / SETS[name]["patches"]


def files(name):
    return sorted(p for p in patches(name).iterdir() if p.suffix.lower() in IMG_EXT)
