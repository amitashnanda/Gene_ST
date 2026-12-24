#!/usr/bin/env python3
"""Responsive viewer for very large CZI, pyramidal TIFF, SVS, PNG, and JPEG images.

This viewer never constructs a
full-resolution slide in memory or blocks the GUI thread.  It progressively
builds and caches a complete low-resolution overview.  Once the user zooms
into a manageable region, only that visible region is read from the source and
rendered in the background.

Examples
--------
Open all supported whole-slide images in a directory::

    python slide_explorer.py /path/to/slides

Open one file at a specific Z plane (without ``--z`` a Z stack opens at its
sharpest plane)::

    python slide_explorer.py \
        "/path/to/slides/slide.czi" --z 5

Open a pyramidal TIFF or SVS file and save patches under one folder::

    python slide_explorer.py /path/to/slide.svs --output-dir ~/patches

Inspect file metadata without starting the GUI::

    python slide_explorer.py /path/to/slides --info

Open PNG or JPEG images (one file or a folder), with a known pixel size::

    python slide_explorer.py /path/to/jpeg_folder --pixel-size-um 0.5

Open the full-resolution image of a 10x Visium sample; its "Spatial
transcriptomics" tab finds the Space Ranger folder nearby and shows the spots::

    python slide_explorer.py .../Inference/small_intestine/A1.jpg \
        --pixel-size-um 0.1725

PNG and JPEG images
-------------------
They open like a single-plane slide (scene 0, mosaic origin 0).  Images up to
32 megapixels are decoded whole.  Larger ones, such as gigapixel JPEG scans,
cannot be read by region, so the first time one is shown a fast reduced-size
decode gives the overview while, in the background, Pillow decodes the full
image once, band by band with little memory, into a lossless tiled TIFF in
the decode cache (``--decode-cache-dir``, default
``~/Library/Caches/gene_st_large_czi_viewer/decoded``).  Detail views and
exports read that cache by region; it is reused while the file's size and
modification time are unchanged, holds about a quarter of the decoded size
(2 GB for a 47,616 x 48,128 px scan), and can be deleted at any time.

Coordinates always refer to the pixel grid stored in the file: an EXIF
orientation is warned about and recorded, never applied.  RGBA, LA, P, L,
and 16-bit images become 8-bit RGB (alpha composited on white, 16-bit
samples reduced to their high byte); RGB pixels are kept as stored.  PNG
and JPEG carry no trusted pixel size, so the µm/px scales need
``--pixel-size-um`` or the Pixel size box.  The coordinates JSON records the
file format, mode, conversion, EXIF orientation, decoder, and where the pixel
size came from.

Viewing
-------
A slide opens filling the image area from its top: a tall slide fills the
width and a wide one the height.  *Fit image* shows the whole slide and *Fill
view* returns to the filled view.  To move, drag (middle-drag in crop mode),
swipe with two fingers on a trackpad, or press the arrow, Page Up/Down, Home,
and End keys.  To zoom, turn the mouse wheel, pinch, or swipe with ⌘ (Ctrl)
held.

Patch export options
--------------------
Focus
    *Current Z plane* exports the plane shown in the viewer.  *Sharpest Z
    (auto)* scores every plane of the selected patch and exports the sharpest
    one.  *Extended focus* merges the Z stack so every part of the patch comes
    from its locally sharpest plane.  The "Sharpest" button next to the Z box
    moves the viewer to the sharpest plane of the selection or visible area.
Scale
    Native pixels, 2x / 4x smaller, or a fixed output pixel size such as
    0.25 µm/px, the pixel size of 40x Aperio scans, so that patches from
    different scanners share one scale.  Shrinking averages the source pixels
    under each output pixel.  Images within 3 % of the target keep their
    native pixels, and patches are never enlarged.
White balance
    Optionally scales R, G, and B so that the slide's empty glass becomes
    neutral grey (240), which removes the scanner's colour cast.  The glass
    colour is measured on the overview and recorded either way.
Format
    Lossless PNG (default), JPEG, lossless TIFF (deflate + predictor), or
    JPEG-compressed TIFF.  JPEG encodes full-resolution colour (4:4:4) when
    imagecodecs is installed.

Saving
------
In crop mode a click places a patch of the chosen output size and a drag
selects any rectangle.  *Save patch* writes into the output folder (one
subfolder per image) without a file dialog.  *Tile selection* cuts the
selection, or the whole image, into patches of that size.  It skips tiles that
are mostly glass, that reach outside the scanned area, or, in Z stacks, whose
sharpest plane is the top or bottom plane (the real focus lies outside the
stack).  Each run writes a CSV listing every tile it read and why skipped
tiles were skipped.

The coordinates JSON written next to each patch records the source region,
the Z plane(s) used, the focus scores, the scale, the colour correction, the
quality checks, and the encoding.

Spatial transcriptomics
-----------------------
The "Spatial transcriptomics" tab shows the same image, at the same view,
with the 55 µm spots of a 10x Visium sample drawn on it, coloured by Leiden
clusters (legend; clusters can be switched off), one gene (search box,
colour bar, percentile clipping of the in-tissue spots), or QC (total counts,
genes detected, % mitochondrial).  Clicking a spot shows its barcode, array
position, clusters, QC, the chosen gene and its top genes; the marker list
colours by a gene when one is clicked.  "Patch folder…" draws the patches of
this image saved in a folder (their coordinates JSON, or the old selector's
patch_coords.txt) and lists the spots inside one.

The Space Ranger folder (filtered_feature_bc_matrix.h5 and spatial/) is found
automatically when it holds this very image (same size and dimensions, equal
sampled bytes), in this image's folder or its parent, three levels down;
"Load Visium sample…" picks one by hand.  A sample whose image dimensions do
not match is refused.  Spot coordinates (pxl_col_in_fullres = x,
pxl_row_in_fullres = y) are this image's level-0 pixels, like the patch
coordinates; spots are drawn 55 µm across (spot_diameter_fullres x 55 / 65).

Clusters, normalised expression and markers are computed once by scanpy in
its own environment (--scanpy-python), through gene_st_visium_prep.py next to
this file; the tab runs it in the background (with progress and Cancel) and
reads its cache with numpy only.  The cache, one folder per sample under
--st-cache-dir (default ~/Library/Caches/gene_st_large_czi_viewer/visium),
holds spots.csv, expr_log1p.npz, genes.tsv, markers_<resolution>.csv,
cluster_colors.json, adata.h5ad and meta.json (every parameter, versions and
source checksums), and is reused while the Space Ranger files are unchanged.
Nothing is read or computed until the tab is opened.

Speed
-----
Decoding JPEG-XR planes and encoding patches is CPU work that holds Python's
GIL, so Z planes, tiles, and overview chunks are processed in parallel worker
processes (``--workers``).  The GPU cannot help: none of the decoders used
here (libCZI/jxrlib, OpenSlide's libjpeg) runs on it.
"""

from __future__ import annotations

import argparse
import collections
from concurrent.futures import (
    FIRST_COMPLETED,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
import copy
import csv
import dataclasses
from datetime import datetime, timezone
import hashlib
import html
import io
import json
import math
import mmap
import multiprocessing
import os
import re
import shutil
import struct
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np
    from aicspylibczi import CziFile
    from PyQt5.QtCore import (
        QEvent,
        QObject,
        QPoint,
        QPointF,
        QProcess,
        QRect,
        QRectF,
        QRunnable,
        QSize,
        Qt,
        QThreadPool,
        QTimer,
        pyqtSignal,
    )
    from PyQt5.QtGui import (
        QBrush,
        QColor,
        QFont,
        QIcon,
        QImage,
        QLinearGradient,
        QPainter,
        QPen,
        QPixmap,
        QRegion,
    )
    from PyQt5.QtWidgets import (
        QApplication,
        QCheckBox,
        QComboBox,
        QCompleter,
        QDoubleSpinBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QListView,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QMessageBox,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSpinBox,
        QStackedWidget,
        QStatusBar,
        QTabBar,
        QToolButton,
        QTreeWidget,
        QTreeWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover - exercised only in an incomplete env
    raise SystemExit(
        "Missing viewer dependency. Activate the Gene_ST environment and install "
        "numpy, aicspylibczi, and PyQt5.\n"
        f"Original import error: {exc}"
    ) from exc

try:
    import openslide
except ImportError:  # CZI viewing remains available without OpenSlide.
    openslide = None

try:
    import tifffile
    import zarr
except ImportError:  # OpenSlide-compatible TIFF/SVS and CZI remain available.
    tifffile = None
    zarr = None

try:
    import imagecodecs
except ImportError:  # JPEG export falls back to Qt's encoder (4:2:0 chroma).
    imagecodecs = None

try:
    import PIL
    from PIL import Image as PILImage
    from PIL import features as pil_features
except ImportError:  # PNG and JPEG viewing needs Pillow; other formats do not.
    PIL = None
    PILImage = None
    pil_features = None

CACHE_VERSION = 2
# PNG and JPEG files are opened with Pillow (backend "pillow").
PILLOW_SUFFIXES = {".png", ".jpg", ".jpeg"}
SUPPORTED_SUFFIXES = {".czi", ".tif", ".tiff", ".svs"} | PILLOW_SUFFIXES
# Formats Pillow may open them as.  A multi-picture JPEG opens through the JPEG
# entry and reports the format "MPO".
PILLOW_FORMATS = ("JPEG", "PNG")
# PNG and JPEG images up to this many pixels are decoded whole, once per
# process.  Larger ones cannot be read by region, so they are decoded once
# into the decode cache: a lossless tiled TIFF that is then read by region.
WHOLE_IMAGE_MAX_PIXELS = 32_000_000
DECODE_CACHE_FORMAT = "GeneST decoded image cache v1"
DECODE_CACHE_TILE = 512
# The decode cache also holds the image shrunk by this factor (overview).
DECODE_CACHE_REDUCTION = 4
# The decode cache never fills its disk beyond this much free space.
DECODE_CACHE_RESERVE_BYTES = 5 * 1024 ** 3
# A full in-memory decode by Pillow (formats that cannot be streamed) may use
# at most this fraction of the physical memory.
FULL_DECODE_MEMORY_FRACTION = 0.4
PIXEL_SIZE_ORIGIN_CLI = "command line (--pixel-size-um)"
PIXEL_SIZE_ORIGIN_GUI = "entered in the viewer"
# How EXIF-aware viewers show an image with each EXIF orientation value.
EXIF_ORIENTATION_TEXT = {
    1: "as stored",
    2: "mirrored left-right",
    3: "rotated 180°",
    4: "mirrored top-bottom",
    5: "mirrored and rotated 90° counter-clockwise",
    6: "rotated 90° clockwise",
    7: "mirrored and rotated 90° clockwise",
    8: "rotated 90° counter-clockwise",
}

# (key, combo-box label, tooltip)
FOCUS_MODES: Tuple[Tuple[str, str, str], ...] = (
    (
        "current",
        "Current Z plane",
        "Export the Z plane shown in the viewer.",
    ),
    (
        "best_plane",
        "Sharpest Z (auto)",
        "Score every Z plane of the patch and export the sharpest single plane.",
    ),
    (
        "extended",
        "Extended focus (merge Z)",
        "Merge the Z stack so each part of the patch comes from its locally "
        "sharpest plane. Reads every plane, so it is the slowest option.",
    ),
)
DOWNSAMPLE_FACTORS = (1, 2, 4)
# Output pixel sizes offered next to the integer factors.  0.25 µm/px is the
# pixel size of 40x Aperio scans, so CZI (0.111 µm/px) and SVS (0.252 µm/px)
# patches can share one scale.
TARGET_PIXEL_SIZES_UM = (0.25, 0.5)
# Images this close to a target keep their native pixels rather than being
# resampled by a fraction of a percent.
TARGET_PIXEL_SIZE_TOLERANCE = 0.03
# key: (combo-box label, accepted file suffixes, lossless)
OUTPUT_FORMATS: Dict[str, Tuple[str, Tuple[str, ...], bool]] = {
    "png": ("PNG · lossless", (".png",), True),
    "jpeg": ("JPEG", (".jpg", ".jpeg"), False),
    "tiff_lossless": ("TIFF · lossless", (".tif", ".tiff"), True),
    "tiff_jpeg": ("TIFF · JPEG", (".tif", ".tiff"), False),
}
DEFAULT_JPEG_QUALITY = 95
# Qt maps PNG quality 50 to zlib level 4: about 2.5x faster than the default
# level, and no larger on stained tissue.
PNG_QT_QUALITY = 50
DEFAULT_PATCH_SIZE = 512
EXTENDED_FOCUS_BLOCK = 32
EXTENDED_FOCUS_MEMORY_BUDGET = 4 * 1024 ** 3
# White balancing maps empty glass to this grey; the headroom above it keeps
# noise in bright glass from clipping.
WHITE_BALANCE_TARGET = 240.0
# Optical density, relative to the slide's glass, above which a pixel counts
# as tissue.  Low enough to keep pale, hematoxylin-only stroma.
TISSUE_OPTICAL_DENSITY = 0.07
DEFAULT_MIN_TISSUE = 0.5
# Tiles with more pure-white pixels than this (the fill outside scanned CZI
# tiles) reach outside the scanned area.
MAX_OUTSIDE_SCAN = 0.01
DEFAULT_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))
# Worker processes for decoding and saving; main() sets it from --workers.
# 1 keeps all work in the calling thread.
WORKER_COUNT = 1
# Pixel size given to images without calibration (--pixel-size-um).
PIXEL_SIZE_OVERRIDE_UM: Optional[float] = None
# Folder of the decode cache of large PNG and JPEG images; main() sets it
# from --decode-cache-dir, and None means default_decode_cache_dir().
DECODE_CACHE_DIR: Optional[Path] = None
# Spatial transcriptomics tab: folder of the Visium analysis caches
# (--st-cache-dir; None means default_st_cache_dir()) and the Python of the
# environment with scanpy that runs gene_st_visium_prep.py (--scanpy-python).
ST_CACHE_DIR: Optional[Path] = None
DEFAULT_SCANPY_PYTHON = Path("/Users/hypernome/miniconda3/envs/gene_st_scanpy/bin/python")
SCANPY_PYTHON: Optional[Path] = None
FOOTER_TEXT = "Developed by Amitash Nanda. All rights reserved."


@dataclass(frozen=True)
class ExportOptions:
    """How a selected patch is focused, scaled, colour-corrected, and encoded."""

    focus_mode: str = "current"
    downsample: int = 1
    output_format: str = "png"
    jpeg_quality: int = DEFAULT_JPEG_QUALITY
    # Output pixel size in µm; when set it replaces ``downsample``.
    target_pixel_size_um: Optional[float] = None
    white_balance: bool = False


@dataclass(frozen=True)
class TileChecks:
    """Quality checks that decide whether a tile is saved."""

    min_tissue: float = DEFAULT_MIN_TISSUE
    skip_out_of_focus: bool = True


@dataclass(frozen=True)
class ImageDescriptor:
    """Small, serializable description of one large image."""

    path: Path
    backend: str
    scene: int
    scene_count: int
    offset_x: int
    offset_y: int
    width: int
    height: int
    dimensions: Dict[str, Tuple[int, int]]
    mosaic_start: int
    mosaic_end: int
    pixel_type: str
    file_size: int
    level_dimensions: Tuple[Tuple[int, int], ...]
    level_downsamples: Tuple[float, ...]
    pixel_size_um: Optional[float] = None
    # The fields below describe PNG and JPEG files (backend "pillow") and stay
    # None for the other backends.  pixel_type then holds the Pillow mode.
    file_format: Optional[str] = None
    bits_per_sample: Optional[int] = None
    # How the pixels become 8-bit RGB; None when RGB pixels are kept as stored.
    mode_conversion: Optional[str] = None
    # The EXIF orientation tag (never applied), or None without one.
    exif_orientation: Optional[int] = None
    # Where pixel_size_um came from (PNG and JPEG have no trusted value).
    pixel_size_origin: Optional[str] = None
    decoder: Optional[str] = None
    # The decode cache TIFF of a large image; None when it is decoded whole.
    decode_cache: Optional[str] = None
    source_mtime_ns: Optional[int] = None

    @classmethod
    def open(cls, path: Path, scene: int = 0) -> "ImageDescriptor":
        suffix = path.suffix.lower()
        if suffix == ".czi":
            descriptor = cls._open_czi(path, scene)
        elif suffix in PILLOW_SUFFIXES:
            descriptor = cls._open_pillow(path, scene)
        else:
            descriptor = cls._open_openslide(path, scene)
        if descriptor.pixel_size_um is None and PIXEL_SIZE_OVERRIDE_UM:
            descriptor = dataclasses.replace(
                descriptor, pixel_size_um=PIXEL_SIZE_OVERRIDE_UM
            )
            if descriptor.backend == "pillow":
                descriptor = dataclasses.replace(
                    descriptor, pixel_size_origin=PIXEL_SIZE_ORIGIN_CLI
                )
        return descriptor

    @classmethod
    def _open_pillow(cls, path: Path, scene: int) -> "ImageDescriptor":
        """Describe a PNG or JPEG from its header, without decoding pixels."""

        if scene != 0:
            raise ValueError(f"{path.suffix.upper()} images have only scene 0")
        header = read_pillow_header(path)
        width, height = header["size"]
        stat = path.stat()
        decode_cache = None
        decoder = pillow_decoder_name(header["format"])
        if width * height > WHOLE_IMAGE_MAX_PIXELS:
            if tifffile is None or zarr is None:
                raise RuntimeError(
                    f"{path.name} is too large to decode whole; its decode cache "
                    "needs tifffile, zarr and imagecodecs."
                )
            tiff_path, _record_path = decode_cache_paths(
                path, stat.st_size, stat.st_mtime_ns, decode_cache_dir()
            )
            decode_cache = str(tiff_path)
        descriptor = cls(
            path=path,
            backend="pillow",
            scene=0,
            scene_count=1,
            offset_x=0,
            offset_y=0,
            width=width,
            height=height,
            dimensions={},
            mosaic_start=0,
            mosaic_end=0,
            pixel_type=header["mode"],
            file_size=stat.st_size,
            level_dimensions=((width, height),),
            level_downsamples=(1.0,),
            pixel_size_um=None,
            file_format=header["format"],
            bits_per_sample=header["bits"],
            mode_conversion=header["conversion"],
            exif_orientation=header["orientation"],
            pixel_size_origin=None,
            decoder=decoder,
            decode_cache=decode_cache,
            source_mtime_ns=stat.st_mtime_ns,
        )
        record = decode_cache_status(descriptor)
        if record is not None:
            descriptor = dataclasses.replace(descriptor, decoder=record["decoder"])
        return descriptor

    @classmethod
    def _open_czi(cls, path: Path, scene: int) -> "ImageDescriptor":
        reader = czi_reader(path)
        if not reader.is_mosaic():
            raise ValueError(f"The file is not a CZI mosaic: {path}")

        boxes = reader.get_all_mosaic_scene_bounding_boxes()
        if scene not in boxes:
            available = ", ".join(map(str, sorted(boxes)))
            raise ValueError(
                f"Scene {scene} does not exist in {path.name}; available scenes: {available}"
            )
        bbox = boxes[scene]

        shapes = reader.get_dims_shape()
        matching_shapes = [
            shape
            for shape in shapes
            if "S" not in shape or int(shape["S"][0]) <= scene < int(shape["S"][1])
        ]
        if not matching_shapes:
            raise ValueError(f"No dimension description found for scene {scene}")

        dimensions: Dict[str, Tuple[int, int]] = {}
        for shape in matching_shapes:
            for dim, limits in shape.items():
                lo, hi = int(limits[0]), int(limits[1])
                if dim not in dimensions:
                    dimensions[dim] = (lo, hi)
                else:
                    old_lo, old_hi = dimensions[dim]
                    dimensions[dim] = (min(old_lo, lo), max(old_hi, hi))

        mosaic_start, mosaic_end = dimensions.get("M", (0, 0))
        return cls(
            path=path,
            backend="czi",
            scene=scene,
            scene_count=len(boxes),
            offset_x=int(bbox.x),
            offset_y=int(bbox.y),
            width=int(bbox.w),
            height=int(bbox.h),
            dimensions=dimensions,
            mosaic_start=int(mosaic_start),
            mosaic_end=int(mosaic_end),
            pixel_type=str(reader.pixel_type),
            file_size=path.stat().st_size,
            level_dimensions=((int(bbox.w), int(bbox.h)),),
            level_downsamples=(1.0,),
            pixel_size_um=czi_pixel_size_um(reader),
        )

    @classmethod
    def _open_openslide(cls, path: Path, scene: int) -> "ImageDescriptor":
        if scene != 0:
            raise ValueError(f"{path.suffix.upper()} images have only scene 0")
        openslide_error: Optional[Exception] = None
        if openslide is not None:
            try:
                slide = openslide.OpenSlide(str(path))
            except Exception as exc:
                openslide_error = exc
            else:
                try:
                    levels = tuple(
                        (int(width), int(height))
                        for width, height in slide.level_dimensions
                    )
                    downsamples = tuple(float(value) for value in slide.level_downsamples)
                    width, height = levels[0]
                    try:
                        pixel_size_um = float(
                            slide.properties[openslide.PROPERTY_NAME_MPP_X]
                        )
                    except (KeyError, TypeError, ValueError):
                        pixel_size_um = None
                finally:
                    slide.close()
                if (
                    path.suffix.lower() in {".tif", ".tiff"}
                    and len(levels) == 1
                    and tifffile is not None
                    and zarr is not None
                ):
                    try:
                        tiff_descriptor = cls._open_tifffile(path)
                    except Exception:
                        pass
                    else:
                        if len(tiff_descriptor.level_dimensions) > 1:
                            return tiff_descriptor
                return cls(
                    path=path,
                    backend="openslide",
                    scene=0,
                    scene_count=1,
                    offset_x=0,
                    offset_y=0,
                    width=width,
                    height=height,
                    dimensions={},
                    mosaic_start=0,
                    mosaic_end=0,
                    pixel_type="rgb24",
                    file_size=path.stat().st_size,
                    level_dimensions=levels,
                    level_downsamples=downsamples,
                    pixel_size_um=pixel_size_um,
                )

        if path.suffix.lower() in {".tif", ".tiff"}:
            return cls._open_tifffile(path)
        if openslide is None:
            raise RuntimeError(
                "OpenSlide is required for SVS viewing. Install openslide-python "
                "and openslide-bin in the active environment."
            )
        raise ValueError(f"OpenSlide could not open {path.name}: {openslide_error}")

    @classmethod
    def _open_tifffile(cls, path: Path) -> "ImageDescriptor":
        if tifffile is None or zarr is None:
            raise RuntimeError(
                "This TIFF is not supported by OpenSlide. Install tifffile, zarr, "
                "and imagecodecs for chunked TIFF fallback support."
            )
        try:
            with tifffile.TiffFile(path) as image:
                series = image.series[0]
                levels_list: List[Tuple[int, int]] = []
                for level in series.levels:
                    if "X" not in level.axes or "Y" not in level.axes:
                        raise ValueError(
                            f"TIFF axes {level.axes!r} do not contain both X and Y"
                        )
                    levels_list.append(
                        (
                            int(level.shape[level.axes.index("X")]),
                            int(level.shape[level.axes.index("Y")]),
                        )
                    )
                levels = tuple(levels_list)
                width, height = levels[0]
                downsamples = tuple(width / max(1, level_width) for level_width, _ in levels)
                pixel_type = str(series.levels[0].dtype)
                pixel_size_um = tiff_pixel_size_um(image.pages[0])
        except Exception as exc:
            raise ValueError(f"tifffile could not open {path.name}: {exc}") from exc
        return cls(
            path=path,
            backend="tifffile",
            scene=0,
            scene_count=1,
            offset_x=0,
            offset_y=0,
            width=width,
            height=height,
            dimensions={},
            mosaic_start=0,
            mosaic_end=0,
            pixel_type=pixel_type,
            file_size=path.stat().st_size,
            level_dimensions=levels,
            level_downsamples=downsamples,
            pixel_size_um=pixel_size_um,
        )

    def dimension_range(self, dim: str) -> Tuple[int, int]:
        return self.dimensions.get(dim, (0, 1))

    def selectors(self, channel: int, z_index: int) -> Dict[str, int]:
        """Return dimension selectors accepted by ``read_mosaic``.

        AICSPyLibCZI requires C even for a one-channel BGR image.  It rejects
        S, B, M, X, Y, and A as mosaic constraints, so those are excluded.
        Other non-spatial dimensions are pinned to their first value.
        """

        selectors: Dict[str, int] = {}
        excluded = {"A", "B", "M", "S", "X", "Y"}
        for dim, (lo, _hi) in self.dimensions.items():
            if dim not in excluded:
                selectors[dim] = lo
        if "C" in self.dimensions:
            selectors["C"] = int(channel)
        if "Z" in self.dimensions:
            selectors["Z"] = int(z_index)
        return selectors

    def tile_selectors(self, channel: int, z_index: int) -> Dict[str, int]:
        """Selectors for individual tile reads, where S is legal and required."""

        selectors = self.selectors(channel, z_index)
        if self.scene_count > 1:
            selectors["S"] = self.scene
        return selectors

    def z_planes(self) -> List[int]:
        """Z-plane indices of a CZI Z stack; empty for other images."""

        if self.backend != "czi" or "Z" not in self.dimensions:
            return []
        start, end = self.dimensions["Z"]
        return list(range(start, end))


def czi_pixel_size_um(reader) -> Optional[float]:
    """Return the CZI X pixel size in micrometres, if the metadata has one."""

    try:
        for distance in reader.meta.findall(".//Scaling/Items/Distance"):
            if distance.get("Id") == "X":
                metres = float(distance.findtext("Value"))
                return metres * 1e6 if metres > 0 else None
    except Exception:
        return None
    return None


def tiff_pixel_size_um(page) -> Optional[float]:
    """Pixel size from TIFF resolution tags; only centimetre units are trusted."""

    try:
        resolution = page.tags.get("XResolution")
        unit = page.tags.get("ResolutionUnit")
        if resolution is None or unit is None or int(unit.value) != 3:
            return None
        numerator, denominator = resolution.value
        pixels_per_cm = numerator / denominator
        return 1e4 / pixels_per_cm if pixels_per_cm > 0 else None
    except Exception:
        return None


def discover_image_files(input_path: Path) -> List[Path]:
    """Resolve a supported file or the supported files in a directory."""

    input_path = input_path.expanduser().resolve()
    if input_path.is_file():
        if input_path.suffix.lower() not in SUPPORTED_SUFFIXES:
            supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise ValueError(f"Expected one of {supported}, got: {input_path}")
        return [input_path]
    if input_path.is_dir():
        paths = sorted(
            p.resolve()
            for p in input_path.iterdir()
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_SUFFIXES
            # macOS "._" resource-fork files on non-Mac drives are not images.
            and not (p.suffix.lower() in PILLOW_SUFFIXES and p.name.startswith("._"))
        )
        if not paths:
            raise ValueError(
                f"No CZI, TIFF, SVS, PNG, or JPEG files found in: {input_path}"
            )
        return paths
    raise FileNotFoundError(f"Path does not exist: {input_path}")


def human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def output_stem(path: Path) -> str:
    """Image file stem for output names, with whitespace runs replaced by '_'."""

    return re.sub(r"\s+", "_", path.stem.strip())


# --- PNG and JPEG images (backend "pillow") ---------------------------------


class DecodeCacheNotReady(RuntimeError):
    """The decode cache of a large PNG or JPEG is missing or out of date."""


class DecodeCancelled(Exception):
    """A decode-cache build was stopped before it finished."""


def pillow_open(path):
    """Open a PNG or JPEG with Pillow; only the header is read until pixels are used.

    Pillow's decompression-bomb limit is lifted, because gigapixel scans
    exceed it by design and these are the user's own files.
    """

    if PILImage is None:
        raise RuntimeError("Pillow is required for PNG and JPEG images")
    PILImage.MAX_IMAGE_PIXELS = None
    return PILImage.open(path, formats=PILLOW_FORMATS)


def read_png_chunks(path: Path) -> dict:
    """IHDR fields and the eXIf payload of a PNG, read without decoding it.

    Pillow only reads chunks up to the image data when it opens a PNG, and
    loads every pixel to look for EXIF after it, so the chunks are walked here.
    """

    result: dict = {}
    with path.open("rb") as handle:
        if handle.read(8) != b"\x89PNG\r\n\x1a\n":
            return result
        while True:
            head = handle.read(8)
            if len(head) < 8:
                break
            length, kind = struct.unpack(">I4s", head)
            if kind == b"IHDR":
                data = handle.read(length)
                if len(data) >= 13:
                    result["bit_depth"] = data[8]
                    result["colour_type"] = data[9]
                    result["interlaced"] = bool(data[12])
            elif kind == b"eXIf":
                # Pillow stores PNG EXIF with this prefix as well.
                result["exif"] = b"Exif\x00\x00" + handle.read(length)
            elif kind == b"IEND":
                break
            else:
                handle.seek(length, os.SEEK_CUR)
            handle.seek(4, os.SEEK_CUR)  # CRC
    return result


def describe_mode_conversion(
    mode: str, bits: int, colour_type: Optional[int], transparency: bool
) -> Optional[str]:
    """How pixels of a Pillow mode become 8-bit RGB; None when kept as stored.

    This is the record of what pillow_to_rgb8() does, written to the JSON.
    """

    alpha = "alpha composited on white: (c * a + 255 * (255 - a) + 127) // 255"
    high_byte = "16-bit samples reduced to 8 bits by Pillow, keeping the high byte"
    if mode == "RGB":
        if bits == 16:
            return high_byte
        if transparency:
            return (
                "none, RGB pixels kept as stored; the PNG's transparent colour "
                "(tRNS) is ignored"
            )
        return None
    if mode == "RGBA":
        if colour_type == 4:  # 16-bit grey + alpha, which Pillow reads as RGBA
            return f"{high_byte}; grey copied to R, G and B; {alpha}"
        return (f"{high_byte}; " if bits == 16 else "") + alpha
    if mode == "LA":
        return f"grey copied to R, G and B; {alpha}"
    if mode == "L":
        text = "grey copied to R, G and B"
        if bits in (2, 4):
            text = (
                f"{bits}-bit grey scaled to 8 bits by Pillow "
                f"(x {255 // (2 ** bits - 1)}); " + text
            )
        if transparency:
            text += "; the PNG's transparent grey level (tRNS) is ignored"
        return text
    if mode == "1":
        return "1-bit black and white expanded to 0 and 255, copied to R, G and B"
    if mode.startswith("I;16") or mode == "I":
        return (
            "16-bit grey reduced to 8 bits by keeping the high byte (v >> 8), "
            "copied to R, G and B"
        )
    if mode == "P":
        text = "palette colours looked up"
        if transparency:
            text += f"; transparent palette entries: {alpha}"
        return text
    if mode == "PA":
        return f"palette colours looked up; {alpha}"
    if mode == "CMYK":
        return "CMYK converted to RGB by Pillow's formula (no colour management)"
    if mode == "YCbCr":
        return "YCbCr converted to RGB by Pillow"
    raise ValueError(f"Pixel mode {mode} is not supported")


def pillow_to_rgb8(image) -> np.ndarray:
    """Pixels of a Pillow image as an H x W x 3 uint8 RGB array (may be read-only).

    RGB pixels are kept as stored; other modes are converted as
    describe_mode_conversion() says.
    """

    mode = image.mode
    if mode == "RGB":
        return np.asarray(image, dtype=np.uint8)
    if mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in image.info):
        return pil_region_to_rgb(image)
    if mode in ("P", "CMYK", "YCbCr"):
        return np.array(image.convert("RGB"), dtype=np.uint8)
    if mode in ("L", "1"):
        grey = np.asarray(image.convert("L") if mode == "1" else image, dtype=np.uint8)
    elif mode.startswith("I;16") or mode == "I":
        values = np.asarray(image)
        if mode == "I":
            values = np.clip(values, 0, 65535)
        grey = (values.astype(np.uint32) >> 8).astype(np.uint8)
    else:
        raise ValueError(f"Pixel mode {mode} is not supported")
    return np.ascontiguousarray(np.repeat(grey[:, :, None], 3, axis=2))


def jpeg_coefficient_bytes(image) -> int:
    """Memory libjpeg needs for all DCT coefficients of a JPEG.

    Progressive JPEGs keep every coefficient in memory while they decode.
    """

    layers = list(getattr(image, "layer", None) or [])
    if not layers:
        return 0
    h_max = max(int(layer[1]) for layer in layers)
    v_max = max(int(layer[2]) for layer in layers)
    width, height = image.size
    total = 0
    for layer in layers:
        columns = math.ceil(math.ceil(width * int(layer[1]) / h_max) / 8)
        rows = math.ceil(math.ceil(height * int(layer[2]) / v_max) / 8)
        total += columns * rows * 64 * 2
    return total


def read_pillow_header(path: Path) -> dict:
    """Format, mode, size, orientation and tags of a PNG or JPEG; no pixels decoded."""

    with pillow_open(path) as image:
        file_format = str(image.format)
        mode = image.mode
        size = (int(image.size[0]), int(image.size[1]))
        info = dict(image.info)
        frames = int(getattr(image, "n_frames", 1) or 1)
        png = read_png_chunks(path) if file_format == "PNG" else {}
        if file_format == "PNG":
            bits = int(png.get("bit_depth", 8))
            if "exif" not in image.info and "exif" in png:
                image.info["exif"] = png["exif"]
            # The base-class method reads EXIF and XMP from the header only;
            # PngImageFile.getexif() would decode every pixel first.
            exif = PILImage.Image.getexif(image)
        else:
            bits = int(getattr(image, "bits", 8) or 8)
            exif = image.getexif()
        orientation = exif.get(0x0112)
        progressive = bool(info.get("progressive") or info.get("progression"))
        coefficient_bytes = jpeg_coefficient_bytes(image) if file_format != "PNG" else 0
    resolution_tag = None
    dpi = info.get("dpi")
    if dpi and dpi[0]:
        resolution_tag = (
            f"{float(dpi[0]):g} x {float(dpi[1]):g} dpi "
            f"(= {25400.0 / float(dpi[0]):.3f} µm/px)"
        )
    elif info.get("jfif_density") and info.get("jfif_unit") == 0:
        density = info["jfif_density"]
        resolution_tag = f"JFIF density {density[0]}:{density[1]} (aspect ratio only)"
    transparency = "transparency" in info
    return {
        "format": file_format,
        "mode": mode,
        "size": size,
        "bits": bits,
        "frames": frames,
        "orientation": int(orientation) if orientation is not None else None,
        "progressive": progressive,
        "interlaced": bool(png.get("interlaced", False)),
        "coefficient_bytes": coefficient_bytes,
        "resolution_tag": resolution_tag,
        "conversion": describe_mode_conversion(
            mode, bits, png.get("colour_type"), transparency
        ),
    }


def pillow_decoder_name(file_format: Optional[str]) -> str:
    """Pillow and its codec library, recorded with every PNG or JPEG patch."""

    version = PIL.__version__ if PIL is not None else "?"
    library = "?"
    try:
        if file_format in ("JPEG", "MPO"):
            turbo = pil_features.version("libjpeg_turbo")
            library = (
                f"libjpeg-turbo {turbo}" if turbo else f"libjpeg {pil_features.version('jpg')}"
            )
        else:
            library = f"zlib {pil_features.version('zlib')}"
    except Exception:
        pass
    return f"Pillow {version} ({library})"


def default_decode_cache_dir() -> Path:
    """~/Library/Caches/gene_st_large_czi_viewer/decoded (~/.cache/... off macOS)."""

    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path.home() / ".cache"
    return base / "gene_st_large_czi_viewer" / "decoded"


def decode_cache_dir() -> Path:
    return DECODE_CACHE_DIR if DECODE_CACHE_DIR is not None else default_decode_cache_dir()


def decode_cache_paths(
    path: Path, size: int, mtime_ns: int, cache_dir: Path
) -> Tuple[Path, Path]:
    """The decode cache TIFF of one version of a file, and its record JSON."""

    material = "|".join((DECODE_CACHE_FORMAT, str(path), str(size), str(mtime_ns)))
    key = hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", path.stem)[:60] or "image"
    return cache_dir / f"{stem}-{key}.tif", cache_dir / f"{stem}-{key}.json"


def decode_cache_status(descriptor: "ImageDescriptor") -> Optional[dict]:
    """The record of a complete decode cache that matches the file, or None.

    A cache is used only while the file's size and modification time are the
    ones it was decoded from.
    """

    if not descriptor.decode_cache:
        return None
    tiff_path = Path(descriptor.decode_cache)
    try:
        record = json.loads(tiff_path.with_suffix(".json").read_text(encoding="utf-8"))
        stat = descriptor.path.stat()
        valid = (
            record.get("format") == DECODE_CACHE_FORMAT
            and record.get("source_path") == str(descriptor.path)
            and record.get("source_size") == stat.st_size == descriptor.file_size
            and record.get("source_mtime_ns")
            == stat.st_mtime_ns
            == descriptor.source_mtime_ns
            and record.get("width") == descriptor.width
            and record.get("height") == descriptor.height
            and record.get("tiff_bytes") == tiff_path.stat().st_size
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return record if valid else None


def free_disk_bytes(path: Path) -> int:
    """Free space on the disk that holds ``path`` or its nearest existing parent."""

    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


def physical_memory_bytes() -> Optional[int]:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def check_decode_memory(nbytes: int, what: str) -> None:
    """Refuse a decode that would need too much of the computer's memory."""

    total = physical_memory_bytes()
    if total and nbytes > FULL_DECODE_MEMORY_FRACTION * total:
        raise RuntimeError(
            f"{what} needs about {human_bytes(nbytes)} of memory, more than "
            f"{FULL_DECODE_MEMORY_FRACTION:.0%} of this computer's {human_bytes(total)}. "
            "Convert the image to a tiled TIFF and open that instead."
        )


def _check_unchanged(descriptor: "ImageDescriptor") -> None:
    stat = descriptor.path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (descriptor.file_size, descriptor.source_mtime_ns):
        raise RuntimeError(
            f"{descriptor.path.name} changed on disk after it was opened; open it again"
        )


_whole_image_lock = threading.Lock()
_whole_image_cache: Dict[Tuple[str, int, Optional[int]], np.ndarray] = {}


def whole_image_rgb(descriptor: "ImageDescriptor") -> np.ndarray:
    """A small PNG or JPEG as read-only 8-bit RGB, decoded once per process."""

    key = (str(descriptor.path), descriptor.file_size, descriptor.source_mtime_ns)
    with _whole_image_lock:
        rgb = _whole_image_cache.get(key)
        if rgb is None:
            _whole_image_cache.clear()
            _check_unchanged(descriptor)
            with pillow_open(descriptor.path) as image:
                rgb = pillow_to_rgb8(image)
            if rgb.shape[:2] != (descriptor.height, descriptor.width):
                raise RuntimeError(
                    f"{descriptor.path.name} decoded to {rgb.shape[1]} x {rgb.shape[0]} "
                    f"px instead of {descriptor.width} x {descriptor.height}"
                )
            rgb.setflags(write=False)
            _whole_image_cache[key] = rgb
    return rgb


def _require_decode_cache(descriptor: "ImageDescriptor") -> Path:
    if decode_cache_status(descriptor) is None:
        raise DecodeCacheNotReady(
            f"The full-resolution pixels of {descriptor.path.name} are not decoded yet "
            "(or the file changed); the viewer decodes them when the image is shown."
        )
    return Path(descriptor.decode_cache)


def read_decode_cache_region(
    path: Path, level: int, x: int, y: int, width: int, height: int
) -> np.ndarray:
    """A rectangle of one level of a decode cache TIFF (always H x W x 3 uint8)."""

    store = tifffile.imread(path, aszarr=True, series=0, level=level)
    try:
        array = zarr.open(store, mode="r")
        region = np.asarray(array[y : y + height, x : x + width])
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            close()
    return np.ascontiguousarray(region)


def read_pillow_region_rgb(
    descriptor: "ImageDescriptor", relative_region: Tuple[int, int, int, int]
) -> np.ndarray:
    """Exact pixels of a full-resolution rectangle of a PNG or JPEG as 8-bit RGB.

    Small images come from their one decode per process; large ones from the
    lossless decode cache.  Neither decodes the file again.
    """

    x, y, width, height = (int(value) for value in relative_region)
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"Invalid region {tuple(relative_region)}")
    if descriptor.decode_cache:
        cache = _require_decode_cache(descriptor)
        return read_decode_cache_region(cache, 0, x, y, width, height)
    return whole_image_rgb(descriptor)[y : y + height, x : x + width].copy()


def read_pillow_view_rgb(
    descriptor: "ImageDescriptor",
    relative_region: Tuple[int, int, int, int],
    requested_downsample: float,
) -> Tuple[np.ndarray, float]:
    """Pixels of a region for display, and their scale relative to the source.

    A view shrunk at least DECODE_CACHE_REDUCTION times is read from the
    decode cache's reduced copy.
    """

    if descriptor.decode_cache and requested_downsample >= DECODE_CACHE_REDUCTION:
        cache = _require_decode_cache(descriptor)
        record = decode_cache_status(descriptor) or {}
        levels = record.get("levels") or []
        if len(levels) > 1:
            x, y, width, height = relative_region
            level_width = int(levels[1][0])
            downsample = descriptor.width / max(1, level_width)
            rgb = read_decode_cache_region(
                cache,
                1,
                max(0, int(math.floor(x / downsample))),
                max(0, int(math.floor(y / downsample))),
                max(1, int(math.ceil(width / downsample))),
                max(1, int(math.ceil(height / downsample))),
            )
            return rgb, 1.0 / downsample
    return read_pillow_region_rgb(descriptor, relative_region), 1.0


def jpeg_draft_rgb(descriptor: "ImageDescriptor", size: Tuple[int, int]) -> np.ndarray:
    """A JPEG decoded at 1/2, 1/4 or 1/8 scale in the DCT domain, then shrunk to ``size``.

    Much faster than a full decode; used for overviews only.
    """

    with pillow_open(descriptor.path) as source:
        if source.info.get("progressive") or source.info.get("progression"):
            check_decode_memory(
                jpeg_coefficient_bytes(source), f"The progressive JPEG {descriptor.path.name}"
            )
        source.draft(source.mode, size)
        source.load()
        if source.size != tuple(size):
            reduced = source.resize(tuple(size), PILImage.Resampling.BOX)
        else:
            reduced = source.copy()
    rgb = pillow_to_rgb8(reduced)
    del reduced
    return rgb


def pillow_overview_rgb(
    descriptor: "ImageDescriptor",
    size: Tuple[int, int],
    cancel: Optional[threading.Event] = None,
) -> np.ndarray:
    """A whole-image overview of a PNG or JPEG, at least about ``size`` pixels."""

    if not descriptor.decode_cache:
        return whole_image_rgb(descriptor)
    record = decode_cache_status(descriptor)
    if record is None and descriptor.file_format not in ("JPEG", "MPO"):
        # PNG cannot be decoded at reduced size: wait for (or make) the cache.
        record, _built = build_decode_cache(descriptor, cancel=cancel)
    if record is not None and len(record.get("levels") or []) > 1:
        level_width, level_height = (int(value) for value in record["levels"][1])
        return read_decode_cache_region(
            Path(descriptor.decode_cache), 1, 0, 0, level_width, level_height
        )
    if record is not None:
        raise RuntimeError("The decode cache holds no reduced copy for an overview")
    return jpeg_draft_rgb(descriptor, size)


class _PillowJpegStream:
    """Pillow's own JPEG decoder, run so that only a few row bands use memory.

    Image.load() decodes into a full-size image, 4 bytes per RGB pixel (9 GB
    for a 2.3-gigapixel scan).  Here the decoder writes into an anonymous
    memory map instead, and rows are given back to the system once they have
    been processed (release()).  Pillow sets the padding byte of every RGB
    pixel it writes to 255, which shows how many rows are complete.  The
    pixels are Pillow's (pillow_jpeg_stream_ok() checks this once).
    """

    def __init__(self, source) -> None:
        self.source = source
        opened = PILImage.open(io.BytesIO(source)) if isinstance(source, bytes) else pillow_open(source)
        with opened as image:
            if image.mode != "RGB" or len(image.tile) != 1 or image.tile[0][0] != "jpeg":
                raise ValueError("Only single-image RGB JPEGs can be streamed")
            self.width, self.height = image.size
            _codec, _extents, self.offset, self.args = image.tile[0][:4]
            self.decoderconfig = image.decoderconfig
        self.stride = self.width * 4
        self.buffer = mmap.mmap(-1, self.stride * self.height)
        self.flat = np.frombuffer(self.buffer, dtype=np.uint8)
        self.released = 0

    def bands(self, band_rows: int):
        """Yield ``(y0, rows)``: complete rows as an RGBX view, top to bottom.

        A view stays valid until release() is called past its last row.
        """

        width, height, stride = self.width, self.height, self.stride
        target = PILImage.core.map_buffer(
            self.buffer, (width, height), "raw", 0, ("RGB", stride, 1)
        )
        decoder = PILImage._getdecoder("RGB", "jpeg", self.args, self.decoderconfig)
        decoder.setimage(target, (0, 0, width, height))
        done = emitted = 0
        handle = (
            io.BytesIO(self.source) if isinstance(self.source, bytes) else open(self.source, "rb")
        )
        try:
            handle.seek(self.offset)
            data = b""
            finished = False
            while emitted < height:
                if not finished:
                    chunk = handle.read(1 << 20)
                    if not chunk:
                        raise OSError("image file is truncated")
                    data += chunk
                    consumed, error = decoder.decode(data)
                    if consumed < 0:
                        if error < 0:
                            raise OSError(f"JPEG decoder error {error}")
                        # Every remaining row must have been written.
                        if not np.all(self.flat[done * stride + 3 : height * stride : stride] == 255):
                            raise OSError("The JPEG decoder stopped before the last row")
                        finished = True
                        done = height
                    else:
                        data = data[consumed:]
                        while done < height and self.flat[done * stride + 3] == 255:
                            done += 1
                while done - emitted >= band_rows or (finished and emitted < height):
                    stop = min(height, emitted + band_rows)
                    rows = self.flat[emitted * stride : stop * stride]
                    yield emitted, rows.reshape(stop - emitted, width, 4)
                    emitted = stop
        finally:
            handle.close()
            decoder.cleanup()
            del decoder, target

    def release(self, stop_row: int) -> None:
        """Give the memory of rows above ``stop_row`` back to the system."""

        end = stop_row * self.stride // mmap.PAGESIZE * mmap.PAGESIZE
        if end > self.released:
            self.buffer.madvise(
                getattr(mmap, "MADV_FREE_REUSABLE", mmap.MADV_DONTNEED),
                self.released,
                end - self.released,
            )
            self.released = end

    def close(self) -> None:
        self.flat = None
        try:
            self.buffer.close()
        except BufferError:  # a view is still alive; it is freed with it
            pass


_jpeg_stream_ok: Optional[bool] = None


def pillow_jpeg_stream_ok() -> bool:
    """Whether streamed decoding gives exactly Pillow's normal pixels here."""

    global _jpeg_stream_ok
    if _jpeg_stream_ok is None:
        try:
            rows, columns = np.mgrid[0:77, 0:97]
            test = np.stack(
                [(columns * 7 + rows * 3) % 256, (columns * rows) % 256, (255 - 2 * columns) % 256],
                axis=2,
            ).astype(np.uint8)
            encoded = io.BytesIO()
            PILImage.fromarray(test).save(encoded, "JPEG", quality=85, subsampling=2)
            data = encoded.getvalue()
            with PILImage.open(io.BytesIO(data)) as image:
                expected = np.asarray(image.convert("RGB"))
            stream = _PillowJpegStream(data)
            got = np.zeros_like(expected)
            try:
                for y0, band in stream.bands(16):
                    got[y0 : y0 + band.shape[0]] = band[:, :, :3]
                    stream.release(y0 + band.shape[0])
            finally:
                band = None
                stream.close()
            _jpeg_stream_ok = bool(np.array_equal(got, expected))
        except Exception:
            _jpeg_stream_ok = False
    return _jpeg_stream_ok


def _encode_cache_band(
    rows: np.ndarray, tile: int, reduction: int, compress: bool
) -> Tuple[List[bytes], np.ndarray]:
    """The encoded tiles of one band of rows, and the band shrunk ``reduction`` times.

    Tiles get TIFF predictor 2 (horizontal differencing) and zstd, both
    lossless; edge tiles are zero-padded as TIFF requires.
    """

    height, width = rows.shape[:2]
    tiles: List[bytes] = []
    for x0 in range(0, width, tile):
        block = np.zeros((tile, tile, 3), dtype=np.uint8)
        part = rows[:, x0 : x0 + tile, :3]
        block[: part.shape[0], : part.shape[1]] = part
        if compress:
            tiles.append(
                imagecodecs.zstd_encode(imagecodecs.delta_encode(block, axis=-2), level=1)
            )
        else:
            tiles.append(block.tobytes())
    small_rows, small_columns = height // reduction, width // reduction
    rgb = rows[: small_rows * reduction, : small_columns * reduction, :3]
    total = rgb[0::reduction].astype(np.uint16)
    for offset in range(1, reduction):
        total += rgb[offset::reduction]
    small = total[:, 0::reduction].copy()
    for offset in range(1, reduction):
        small += total[:, offset::reduction]
    area = reduction * reduction
    return tiles, ((small + area // 2) // area).astype(np.uint8)


def _write_decode_cache_tiff(
    path: Path,
    width: int,
    height: int,
    bands,
    release,
    progress=None,
    cancel: Optional[threading.Event] = None,
) -> Tuple[int, int]:
    """Write bands of rows as a tiled TIFF with a reduced copy as a sub-IFD.

    Returns the size of the reduced copy.  Tiles are encoded by a few threads
    while the bands are still being decoded.
    """

    tile = DECODE_CACHE_TILE
    reduction = DECODE_CACHE_REDUCTION
    compress = imagecodecs is not None
    reduced = np.zeros((height // reduction, width // reduction, 3), dtype=np.uint8)
    # Each band in flight keeps 512 decoded rows in memory (97 MB for a
    # 47,616 px wide RGB scan), so few threads and a short queue.
    threads = max(2, min(4, (os.cpu_count() or 4) - 2))
    floor_bytes = DECODE_CACHE_RESERVE_BYTES // 2

    def tile_bytes():
        with ThreadPoolExecutor(max_workers=threads) as executor:
            pending: collections.deque = collections.deque()

            def finish():
                future, y0, stop = pending.popleft()
                tiles, small = future.result()
                reduced[y0 // reduction : y0 // reduction + small.shape[0], : small.shape[1]] = small
                release(stop)
                # Reported before yielding: tifffile stops pulling after the last tile.
                if progress is not None:
                    progress(stop / height)
                yield from tiles

            covered = 0
            for number, (y0, rows) in enumerate(bands):
                if cancel is not None and cancel.is_set():
                    raise DecodeCancelled()
                if number % 8 == 0 and free_disk_bytes(path.parent) < floor_bytes:
                    raise RuntimeError(
                        f"Stopped decoding: the disk of {path.parent} has less than "
                        f"{human_bytes(floor_bytes)} free"
                    )
                if y0 != covered or rows.shape[1] != width:
                    raise RuntimeError(f"Decoded rows out of order at row {y0}")
                covered = y0 + rows.shape[0]
                future = executor.submit(_encode_cache_band, rows, tile, reduction, compress)
                pending.append((future, y0, covered))
                while len(pending) > threads:
                    yield from finish()
            if covered != height:
                raise RuntimeError(f"Decoding stopped at row {covered} of {height}")
            while pending:
                yield from finish()

    options = dict(photometric="rgb", tile=(tile, tile), metadata=None)
    if compress:
        options.update(compression="zstd", predictor=True)
    has_reduced = reduced.shape[0] > 0 and reduced.shape[1] > 0
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        writer.write(
            tile_bytes(),
            shape=(height, width, 3),
            dtype=np.uint8,
            subifds=1 if has_reduced else 0,
            **options,
        )
        if cancel is not None and cancel.is_set():
            raise DecodeCancelled()
        if has_reduced:
            if compress:
                options["compressionargs"] = {"level": 1}
            writer.write(reduced, subfiletype=1, maxworkers=threads, **options)
    return reduced.shape[1], reduced.shape[0]


def _pillow_full_bands(image, band_rows: int):
    """Yield ``(y0, rgb)`` bands of a fully decoded Pillow image."""

    width, height = image.size
    for y0 in range(0, height, band_rows):
        y1 = min(height, y0 + band_rows)
        yield y0, pillow_to_rgb8(image.crop((0, y0, width, y1)))


_decode_build_locks: Dict[str, threading.Lock] = {}
_decode_build_locks_guard = threading.Lock()


def _decode_build_lock(key: str) -> threading.Lock:
    with _decode_build_locks_guard:
        return _decode_build_locks.setdefault(key, threading.Lock())


def _remove_stale_decode_caches(source: Path, keep_tiff: Path) -> None:
    """Delete caches of older versions of ``source`` and abandoned partial files."""

    cache_dir = keep_tiff.parent
    for record_path in cache_dir.glob("*.json"):
        if record_path == keep_tiff.with_suffix(".json"):
            continue
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("source_path") == str(source):
            for stale in (record_path.with_suffix(".tif"), record_path):
                try:
                    stale.unlink()
                except OSError:
                    pass
    for partial in cache_dir.glob(f".{keep_tiff.stem}*.part"):
        try:
            pid = int(partial.name.rsplit(".", 2)[-2])
            os.kill(pid, 0)  # still being written by a running viewer
        except ProcessLookupError:
            try:
                partial.unlink()
            except OSError:
                pass
        except (ValueError, OSError):
            pass


def build_decode_cache(
    descriptor: "ImageDescriptor",
    progress=None,
    cancel: Optional[threading.Event] = None,
) -> Tuple[dict, bool]:
    """Decode a large PNG or JPEG once into its decode cache.

    Returns the cache record and whether it was built now (False: an existing
    cache was reused).  Threads that ask for the same cache wait for one build.
    RGB JPEGs are streamed through Pillow's decoder with little memory; other
    images are decoded whole by Pillow, if that fits in memory.
    """

    if not descriptor.decode_cache:
        raise ValueError(f"{descriptor.path.name} is decoded whole and has no decode cache")
    tiff_path = Path(descriptor.decode_cache)
    record_path = tiff_path.with_suffix(".json")
    with _decode_build_lock(str(tiff_path)):
        record = decode_cache_status(descriptor)
        if record is not None:
            return record, False
        _check_unchanged(descriptor)
        width, height = descriptor.width, descriptor.height
        raw_bytes = width * height * 3
        header = read_pillow_header(descriptor.path)
        is_jpeg = descriptor.file_format in ("JPEG", "MPO")
        stream_jpeg = is_jpeg and descriptor.pixel_type == "RGB" and pillow_jpeg_stream_ok()
        decode_to_disk = (
            not stream_jpeg
            and is_jpeg
            and descriptor.pixel_type == "RGB"
            and imagecodecs is not None
        )
        if is_jpeg and header["progressive"]:
            check_decode_memory(
                header["coefficient_bytes"], f"The progressive JPEG {descriptor.path.name}"
            )
        if not stream_jpeg and not decode_to_disk:
            pillow_bytes = {"L": 1, "P": 1, "1": 1}.get(descriptor.pixel_type, 4)
            if descriptor.pixel_type.startswith("I;16"):
                pillow_bytes = 2
            check_decode_memory(width * height * pillow_bytes, f"Decoding {descriptor.path.name}")

        cache_dir = tiff_path.parent
        cache_dir.mkdir(parents=True, exist_ok=True)
        needed = (raw_bytes // 2 if imagecodecs is not None else raw_bytes) + (
            raw_bytes if decode_to_disk else 0
        )
        free = free_disk_bytes(cache_dir)
        if free - needed < DECODE_CACHE_RESERVE_BYTES:
            raise RuntimeError(
                f"Decoding {descriptor.path.name} needs up to {human_bytes(needed)} in "
                f"{cache_dir}, but that disk has {human_bytes(free)} free and "
                f"{human_bytes(DECODE_CACHE_RESERVE_BYTES)} is kept free. Free some space "
                "or choose another folder with --decode-cache-dir."
            )
        _remove_stale_decode_caches(descriptor.path, tiff_path)

        started = time.monotonic()
        # Temporary names end in ".<pid>.part" (see _remove_stale_decode_caches).
        partial = tiff_path.with_name(f".{tiff_path.stem}.{os.getpid()}.part")
        scratch = tiff_path.with_name(f".{tiff_path.stem}.raw.{os.getpid()}.part")
        stream = None
        image = None
        decoded = None
        bands = None
        try:
            if stream_jpeg:
                stream = _PillowJpegStream(descriptor.path)
                bands, release = stream.bands(DECODE_CACHE_TILE), stream.release
                decoder = pillow_decoder_name(descriptor.file_format)
            elif decode_to_disk:
                # Pillow cannot stream here: libjpeg-turbo via imagecodecs
                # decodes into a temporary file instead of memory.
                decoded = np.memmap(scratch, dtype=np.uint8, mode="w+", shape=(height, width, 3))
                imagecodecs.jpeg8_decode(descriptor.path.read_bytes(), out=decoded)
                bands = (
                    (y0, decoded[y0 : y0 + DECODE_CACHE_TILE])
                    for y0 in range(0, height, DECODE_CACHE_TILE)
                )
                release = lambda _stop: None
                decoder = (
                    f"imagecodecs {imagecodecs.__version__} jpeg8 "
                    f"({imagecodecs.jpeg8_version()})"
                )
            else:
                image = pillow_open(descriptor.path)
                image.load()
                bands = _pillow_full_bands(image, DECODE_CACHE_TILE)
                release = lambda _stop: None
                decoder = pillow_decoder_name(descriptor.file_format)
            reduced_width, reduced_height = _write_decode_cache_tiff(
                partial, width, height, bands, release, progress, cancel
            )
            os.replace(partial, tiff_path)
        except BaseException:
            try:
                partial.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        finally:
            if bands is not None and hasattr(bands, "close"):
                bands.close()
            if stream is not None:
                stream.close()
            if image is not None:
                image.close()
            if decoded is not None:
                del decoded
                try:
                    scratch.unlink(missing_ok=True)
                except OSError:
                    pass
        levels = [[width, height]]
        if reduced_width and reduced_height:
            levels.append([reduced_width, reduced_height])
        record = {
            "format": DECODE_CACHE_FORMAT,
            "source_path": str(descriptor.path),
            "source_size": descriptor.file_size,
            "source_mtime_ns": descriptor.source_mtime_ns,
            "width": width,
            "height": height,
            "levels": levels,
            "decoder": decoder,
            "mode_conversion": descriptor.mode_conversion,
            "encoding": (
                f"tiled TIFF, {DECODE_CACHE_TILE} px tiles, "
                + (
                    "zstd + horizontal predictor (lossless)"
                    if imagecodecs is not None
                    else "uncompressed"
                )
            ),
            "tiff_bytes": tiff_path.stat().st_size,
            "build_seconds": round(time.monotonic() - started, 1),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        temporary = record_path.with_name(f".{tiff_path.stem}.json.{os.getpid()}.part")
        temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, record_path)
        return record, True


def pillow_metadata_fields(descriptor: "ImageDescriptor") -> dict:
    """JSON fields added for PNG and JPEG sources (backend "pillow")."""

    return {
        "source_file_format": descriptor.file_format,
        "source_pixel_mode": descriptor.pixel_type,
        "source_bits_per_sample": descriptor.bits_per_sample,
        "source_mode_conversion": descriptor.mode_conversion,
        "source_exif_orientation": descriptor.exif_orientation,
        "source_orientation_applied": False,
        "source_pixel_size_origin": (
            descriptor.pixel_size_origin if descriptor.pixel_size_um else None
        ),
        "source_decoder": descriptor.decoder,
    }


def orientation_warning(descriptor: "ImageDescriptor") -> Optional[str]:
    """A warning for an EXIF orientation other than 1, which is never applied."""

    value = descriptor.exif_orientation
    if value in (None, 1):
        return None
    shown = EXIF_ORIENTATION_TEXT.get(value, "transformed")
    return (
        f"EXIF orientation {value} is NOT applied: coordinates use the stored "
        f"pixel grid, while EXIF-aware viewers show this image {shown}."
    )


def pillow_info_lines(descriptor: "ImageDescriptor") -> List[str]:
    """Lines describing a PNG or JPEG for --info."""

    header = read_pillow_header(descriptor.path)
    expected = "PNG" if descriptor.path.suffix.lower() == ".png" else "JPEG"
    line = f"format: {header['format']}"
    if header["format"] not in (expected, "MPO" if expected == "JPEG" else expected):
        line += f" (the file name says {descriptor.path.suffix})"
    details = [f"mode {header['mode']}", f"{header['bits']} bits per sample"]
    if header["progressive"]:
        details.append("progressive")
    if header["interlaced"]:
        details.append("interlaced")
    if header["frames"] > 1:
        details.append(f"{header['frames']} frames (only the first is used)")
    lines = [line + ", " + ", ".join(details)]
    warning = orientation_warning(descriptor)
    if descriptor.exif_orientation is None:
        lines.append("EXIF orientation: none")
    elif warning is None:
        lines.append(f"EXIF orientation: {descriptor.exif_orientation} (as stored)")
    else:
        lines.append(f"WARNING: {warning}")
    if descriptor.pixel_size_um:
        lines.append(f"pixel size from: {descriptor.pixel_size_origin}")
    else:
        lines.append(
            "pixel size: unknown (PNG and JPEG resolution tags are not trusted); "
            "give it with --pixel-size-um"
        )
    if header["resolution_tag"]:
        lines.append(f"resolution tag (not used): {header['resolution_tag']}")
    lines.append(
        "conversion to 8-bit RGB: "
        + (descriptor.mode_conversion or "none, RGB pixels kept as stored")
    )
    lines.append(f"decoder: {descriptor.decoder}")
    if not descriptor.decode_cache:
        lines.append("full resolution: decoded whole when first read")
    else:
        record = decode_cache_status(descriptor)
        if record is not None:
            lines.append(
                f"decode cache: {descriptor.decode_cache} "
                f"({human_bytes(int(record['tiff_bytes']))}, ready)"
            )
        else:
            cache_dir = Path(descriptor.decode_cache).parent
            lines.append(
                "decode cache: not built yet; the viewer decodes the image once, "
                f"when it is first shown, into {cache_dir} (usually about a quarter "
                f"of {human_bytes(descriptor.width * descriptor.height * 3)}; "
                f"{human_bytes(free_disk_bytes(cache_dir))} free there now)"
            )
    return lines


_reader_cache = threading.local()
_READERS_PER_THREAD = 4


def czi_reader(path: Path) -> CziFile:
    """A CZI reader for the calling thread, opened once per file.

    Opening a CZI parses its whole subblock directory, which is slow for big
    Z stacks, so readers are reused.  They are never shared between threads.
    """

    readers = getattr(_reader_cache, "readers", None)
    if readers is None:
        readers = _reader_cache.readers = {}
    key = str(path)
    reader = readers.pop(key, None)
    if reader is None:
        reader = CziFile(path)
    readers[key] = reader
    while len(readers) > _READERS_PER_THREAD:
        readers.pop(next(iter(readers)))
    return reader


_process_pool: Optional[ProcessPoolExecutor] = None
_process_pool_lock = threading.Lock()
_in_worker_process = False


def _mark_worker_process() -> None:
    global _in_worker_process
    _in_worker_process = True


def process_pool() -> Optional[ProcessPoolExecutor]:
    """The shared worker processes, or None to work in the calling thread.

    JPEG-XR decoding and PNG encoding hold the GIL, so threads run them one
    at a time; separate processes use every CPU core (reading 7 Z planes of a
    1024 x 1024 region takes 2.2 s in one process, 0.33 s in seven).  Worker
    processes never start pools of their own.
    """

    global _process_pool
    if _in_worker_process or WORKER_COUNT <= 1:
        return None
    with _process_pool_lock:
        if _process_pool is None:
            _process_pool = ProcessPoolExecutor(
                max_workers=WORKER_COUNT,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_mark_worker_process,
            )
        return _process_pool


def discard_process_pool() -> None:
    """Stop the worker processes; the next process_pool() call starts new ones."""

    global _process_pool
    with _process_pool_lock:
        pool, _process_pool = _process_pool, None
    if pool is not None:
        pool.shutdown(wait=False, cancel_futures=True)


def run_jobs(function, jobs: Sequence[tuple], progress=None) -> list:
    """Return ``[function(*job) for job in jobs]``, using worker processes.

    ``function`` must be a module-level function.  ``progress(done, total)``
    is called as jobs finish.  If the worker processes have died, the jobs
    run in the calling thread instead.
    """

    pool = process_pool()
    if pool is not None and len(jobs) > 1:
        try:
            futures = [pool.submit(function, *job) for job in jobs]
            for done, _future in enumerate(as_completed(futures), start=1):
                if progress is not None:
                    progress(done, len(futures))
            return [future.result() for future in futures]
        except BrokenProcessPool:
            discard_process_pool()
    results = []
    for job in jobs:
        results.append(function(*job))
        if progress is not None:
            progress(len(results), len(jobs))
    return results


def array_to_rgb(array: np.ndarray, pixel_type: str) -> np.ndarray:
    """Normalize an AICSPyLibCZI result to contiguous H x W x 3 uint8 RGB."""

    image = np.asarray(array)
    image = np.squeeze(image)

    while image.ndim > 3:
        image = image[0]

    if image.ndim == 2:
        image = np.repeat(image[:, :, None], 3, axis=2)
    elif image.ndim == 3:
        if image.shape[-1] in (1, 3, 4):
            pass
        elif image.shape[0] in (1, 3, 4):
            image = np.moveaxis(image, 0, -1)
        else:
            raise ValueError(f"Cannot identify color axis in CZI array shape {image.shape}")
        if image.shape[-1] == 1:
            image = np.repeat(image, 3, axis=2)
        elif image.shape[-1] == 4:
            image = image[:, :, :3]
    else:
        raise ValueError(f"Unexpected CZI array shape: {image.shape}")

    if image.dtype != np.uint8:
        finite = image[np.isfinite(image)]
        if finite.size == 0:
            image = np.zeros(image.shape, dtype=np.uint8)
        else:
            low, high = np.percentile(finite, (0.5, 99.5))
            if high <= low:
                high = low + 1.0
            image = np.clip((image.astype(np.float32) - low) * 255.0 / (high - low), 0, 255)
            image = image.astype(np.uint8)

    # Zeiss bgr24 data has three samples in B, G, R order on the last axis.
    if pixel_type.lower().startswith("bgr") and image.shape[-1] >= 3:
        image = image[:, :, ::-1]
    return np.ascontiguousarray(image[:, :, :3])


def rgb_to_qimage(rgb: np.ndarray) -> QImage:
    """Create an owning QImage (safe after the NumPy array is released)."""

    height, width, _channels = rgb.shape
    image = QImage(rgb.data, width, height, int(rgb.strides[0]), QImage.Format_RGB888)
    return image.copy()


def pil_region_to_rgb(image) -> np.ndarray:
    """Convert an OpenSlide PIL region to RGB, composited on white."""

    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    color = rgba[:, :, :3].astype(np.uint16)
    alpha = rgba[:, :, 3:4].astype(np.uint16)
    rgb = (color * alpha + 255 * (255 - alpha) + 127) // 255
    return np.ascontiguousarray(rgb.astype(np.uint8))


def best_pyramid_level(descriptor: ImageDescriptor, requested_downsample: float) -> int:
    """Choose the coarsest level that is not coarser than requested."""

    best = 0
    for index, downsample in enumerate(descriptor.level_downsamples):
        if downsample <= requested_downsample:
            best = index
        else:
            break
    return best


def read_tifffile_region_rgb(
    path: Path,
    level_index: int,
    x: int,
    y: int,
    width: int,
    height: int,
) -> np.ndarray:
    """Read one TIFF region through tifffile's chunked Zarr interface."""

    if tifffile is None or zarr is None:
        raise RuntimeError("tifffile and zarr are required for TIFF fallback reads")
    with tifffile.TiffFile(path) as image:
        level = image.series[0].levels[level_index]
        axes = level.axes
        shape = level.shape

    store = tifffile.imread(path, aszarr=True, series=0, level=level_index)
    try:
        array = zarr.open(store, mode="r")
        selection = []
        for axis, axis_size in zip(axes, shape):
            if axis == "Y":
                selection.append(slice(y, min(y + height, int(axis_size))))
            elif axis == "X":
                selection.append(slice(x, min(x + width, int(axis_size))))
            elif axis == "S" or (axis == "C" and int(axis_size) in (3, 4)):
                selection.append(slice(None))
            else:
                selection.append(0)
        region = np.asarray(array[tuple(selection)])
    finally:
        close = getattr(store, "close", None)
        if close is not None:
            close()
    return array_to_rgb(region, "rgb24")


def sampled_regions(width: int, height: int, requested: int) -> List[Tuple[int, int, int, int]]:
    """Return evenly distributed level-0 regions for a non-pyramidal slide."""

    if requested <= 0:
        return []
    aspect = width / max(1, height)
    columns = max(1, int(math.ceil(math.sqrt(requested * aspect))))
    rows = max(1, int(math.ceil(requested / columns)))
    tile_width = min(1024, width)
    tile_height = min(1024, height)
    regions: List[Tuple[int, int, int, int]] = []
    for row in range(rows):
        center_y = (row + 0.5) * height / rows
        y = min(max(0, int(center_y - tile_height / 2)), height - tile_height)
        for column in range(columns):
            if len(regions) >= requested:
                return regions
            center_x = (column + 0.5) * width / columns
            x = min(max(0, int(center_x - tile_width / 2)), width - tile_width)
            regions.append((x, y, tile_width, tile_height))
    return regions


def progressive_indices(start: int, end: int, requested: int) -> List[int]:
    """Evenly sample M indices, ordered so early results cover the range."""

    count = max(0, end - start)
    if count == 0 or requested <= 0:
        return []
    number = min(count, requested)
    values = np.linspace(start, end - 1, num=number, dtype=np.int64)
    unique = list(dict.fromkeys(int(value) for value in values))

    # Breadth-first midpoint ordering gives useful spatial/acquisition coverage
    # before the complete sample set has loaded.
    order: List[int] = []
    queue: List[Tuple[int, int]] = [(0, len(unique) - 1)]
    seen = set()
    while queue:
        lo, hi = queue.pop(0)
        if lo > hi:
            continue
        for pos in (lo, hi, (lo + hi) // 2):
            if pos not in seen:
                seen.add(pos)
                order.append(unique[pos])
        mid = (lo + hi) // 2
        if lo + 1 <= mid - 1:
            queue.append((lo + 1, mid - 1))
        if mid + 1 <= hi - 1:
            queue.append((mid + 1, hi - 1))
    return order


class OverviewSignals(QObject):
    sample = pyqtSignal(object)
    finished = pyqtSignal(object)


class OverviewWorker(QRunnable):
    """Build a dense whole-image overview without blocking the GUI thread."""

    def __init__(
        self,
        token: int,
        descriptor: ImageDescriptor,
        selectors: Dict[str, int],
        sample_count: int,
        thumbnail_size: QSize,
        overview_size: QSize,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self.token = token
        self.descriptor = descriptor
        self.selectors = selectors
        self.indices = progressive_indices(
            descriptor.mosaic_start, descriptor.mosaic_end, sample_count
        )
        self.thumbnail_size = thumbnail_size
        self.overview_size = overview_size
        self.sample_count = sample_count
        self.cancel_event = cancel_event
        self.signals = OverviewSignals()

    def run(self) -> None:  # pragma: no cover - integration exercised with large images
        if self.descriptor.backend == "czi":
            self._run_czi_dense()
            return
        if self.descriptor.backend == "openslide":
            self._run_openslide()
            return
        if self.descriptor.backend == "tifffile":
            self._run_tifffile()
            return
        if self.descriptor.backend == "pillow":
            self._run_pillow()
            return

    def _run_pillow(self) -> None:
        """Overview of a PNG or JPEG: the image itself when small; otherwise the
        decode cache's reduced copy, or a fast reduced-size JPEG decode."""

        valid = 0
        errors = 0
        error_examples: List[str] = []
        try:
            size = (
                max(1, self.overview_size.width()),
                max(1, self.overview_size.height()),
            )
            rgb = pillow_overview_rgb(self.descriptor, size, self.cancel_event)
            image = rgb_to_qimage(rgb)
            del rgb
            if (image.width(), image.height()) != size:
                image = image.scaled(
                    self.overview_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
            valid = 1
            self.signals.sample.emit(
                {
                    "token": self.token,
                    "done": 1,
                    "total": 1,
                    "full_overview": True,
                    "image": image,
                }
            )
        except Exception as exc:
            errors += 1
            error_examples.append(f"{type(exc).__name__}: {exc}")
        finally:
            self.signals.finished.emit(
                {
                    "token": self.token,
                    "valid": valid,
                    "errors": errors,
                    "error_examples": error_examples,
                    "cancelled": self.cancel_event.is_set(),
                    "dense_overview": valid > 0,
                }
            )

    def _run_czi_dense(self) -> None:
        valid = 0
        errors = 0
        error_examples: List[str] = []
        try:
            overview_width = max(1, self.overview_size.width())
            overview_height = max(1, self.overview_size.height())
            target_chunks = max(8, min(128, self.sample_count))
            columns = max(
                1,
                int(
                    round(
                        math.sqrt(
                            target_chunks
                            * self.descriptor.width
                            / max(1, self.descriptor.height)
                        )
                    )
                ),
            )
            rows = max(1, int(math.ceil(target_chunks / columns)))
            total = rows * columns
            done = 0
            selectors = {
                dim: value
                for dim, value in self.selectors.items()
                if dim not in {"M", "S"}
            }

            # (source region in mosaic coordinates, scale, target rectangle)
            chunks = []
            for row in range(rows):
                source_y0 = int(round(row * self.descriptor.height / rows))
                source_y1 = int(round((row + 1) * self.descriptor.height / rows))
                target_y0 = int(round(row * overview_height / rows))
                target_y1 = int(round((row + 1) * overview_height / rows))
                for column in range(columns):
                    source_x0 = int(round(column * self.descriptor.width / columns))
                    source_x1 = int(
                        round((column + 1) * self.descriptor.width / columns)
                    )
                    target_x0 = int(round(column * overview_width / columns))
                    target_x1 = int(round((column + 1) * overview_width / columns))
                    source_width = max(1, source_x1 - source_x0)
                    source_height = max(1, source_y1 - source_y0)
                    target_width = max(1, target_x1 - target_x0)
                    target_height = max(1, target_y1 - target_y0)
                    scale = min(
                        target_width / source_width,
                        target_height / source_height,
                    )
                    chunks.append(
                        (
                            (
                                self.descriptor.offset_x + source_x0,
                                self.descriptor.offset_y + source_y0,
                                source_width,
                                source_height,
                            ),
                            max(scale, 1e-6),
                            (target_x0, target_y0, target_width, target_height),
                        )
                    )

            def emit_chunk(target, rgb=None, exc=None) -> None:
                nonlocal done, valid, errors
                done += 1
                if exc is not None:
                    errors += 1
                    if len(error_examples) < 3:
                        error_examples.append(
                            f"overview chunk {done}: {type(exc).__name__}: {exc}"
                        )
                    self.signals.sample.emit(
                        {"token": self.token, "done": done, "total": total, "error": True}
                    )
                    return
                image = rgb_to_qimage(rgb).scaled(
                    target[2], target[3], Qt.IgnoreAspectRatio, Qt.SmoothTransformation
                )
                valid += 1
                self.signals.sample.emit(
                    {
                        "token": self.token,
                        "done": done,
                        "total": total,
                        "overview_chunk": True,
                        "target": target,
                        "image": image,
                    }
                )

            pool = process_pool()
            if pool is not None:
                try:
                    futures = {
                        pool.submit(
                            _overview_chunk_job, self.descriptor, selectors, region, scale
                        ): target
                        for region, scale, target in chunks
                    }
                    for future in as_completed(futures):
                        if self.cancel_event.is_set():
                            for pending in futures:
                                pending.cancel()
                            break
                        try:
                            emit_chunk(futures[future], rgb=future.result())
                        except BrokenProcessPool:
                            raise
                        except Exception as exc:
                            emit_chunk(futures[future], exc=exc)
                    chunks = []
                except BrokenProcessPool:
                    discard_process_pool()
                    done = valid = 0
            for region, scale, target in chunks:
                if self.cancel_event.is_set():
                    break
                try:
                    rgb = _overview_chunk_job(self.descriptor, selectors, region, scale)
                except Exception as exc:
                    emit_chunk(target, exc=exc)
                else:
                    emit_chunk(target, rgb=rgb)
        except Exception as exc:
            errors += 1
            error_examples.append(f"{type(exc).__name__}: {exc}")
        finally:
            self.signals.finished.emit(
                {
                    "token": self.token,
                    "valid": valid,
                    "errors": errors,
                    "error_examples": error_examples,
                    "cancelled": self.cancel_event.is_set(),
                    "dense_overview": valid > 0,
                }
            )

    def _run_flat_dense_chunks(self, read_region_rgb) -> Tuple[int, int, List[str]]:
        """Build a dense overview from bounded level-0 reads."""

        valid = 0
        errors = 0
        error_examples: List[str] = []
        source_edge = 4096
        columns = max(1, int(math.ceil(self.descriptor.width / source_edge)))
        rows = max(1, int(math.ceil(self.descriptor.height / source_edge)))
        total = rows * columns
        overview_width = max(1, self.overview_size.width())
        overview_height = max(1, self.overview_size.height())
        done = 0

        for row in range(rows):
            source_y0 = row * source_edge
            source_y1 = min(self.descriptor.height, source_y0 + source_edge)
            target_y0 = int(round(source_y0 / self.descriptor.height * overview_height))
            target_y1 = int(round(source_y1 / self.descriptor.height * overview_height))
            for column in range(columns):
                if self.cancel_event.is_set():
                    break
                source_x0 = column * source_edge
                source_x1 = min(self.descriptor.width, source_x0 + source_edge)
                target_x0 = int(
                    round(source_x0 / self.descriptor.width * overview_width)
                )
                target_x1 = int(
                    round(source_x1 / self.descriptor.width * overview_width)
                )
                source_width = max(1, source_x1 - source_x0)
                source_height = max(1, source_y1 - source_y0)
                target_width = max(1, target_x1 - target_x0)
                target_height = max(1, target_y1 - target_y0)
                done += 1
                try:
                    rgb = read_region_rgb(
                        source_x0, source_y0, source_width, source_height
                    )
                    image = rgb_to_qimage(rgb).scaled(
                        target_width,
                        target_height,
                        Qt.IgnoreAspectRatio,
                        Qt.SmoothTransformation,
                    )
                    valid += 1
                    self.signals.sample.emit(
                        {
                            "token": self.token,
                            "done": done,
                            "total": total,
                            "overview_chunk": True,
                            "target": (
                                target_x0,
                                target_y0,
                                target_width,
                                target_height,
                            ),
                            "image": image,
                        }
                    )
                except Exception as exc:
                    errors += 1
                    if len(error_examples) < 3:
                        error_examples.append(
                            f"overview chunk {done}: {type(exc).__name__}: {exc}"
                        )
                    self.signals.sample.emit(
                        {
                            "token": self.token,
                            "done": done,
                            "total": total,
                            "error": True,
                        }
                    )
            if self.cancel_event.is_set():
                break
        return valid, errors, error_examples

    def _run_openslide(self) -> None:
        valid = 0
        errors = 0
        error_examples: List[str] = []
        try:
            if openslide is None:
                raise RuntimeError("OpenSlide is not installed")
            slide = openslide.OpenSlide(str(self.descriptor.path))
            try:
                if len(self.descriptor.level_dimensions) > 1:
                    requested_downsample = max(
                        1.0,
                        self.descriptor.width / max(1, self.overview_size.width()),
                        self.descriptor.height / max(1, self.overview_size.height()),
                    )
                    level = slide.get_best_level_for_downsample(requested_downsample)
                    level_width, level_height = self.descriptor.level_dimensions[level]
                    while (
                        level + 1 < len(self.descriptor.level_dimensions)
                        and level_width * level_height > 100_000_000
                    ):
                        level += 1
                        level_width, level_height = self.descriptor.level_dimensions[level]
                    region = slide.read_region(
                        (0, 0), level, (level_width, level_height)
                    )
                    rgb = pil_region_to_rgb(region)
                    image = rgb_to_qimage(rgb).scaled(
                        self.overview_size,
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation,
                    )
                    valid = 1
                    self.signals.sample.emit(
                        {
                            "token": self.token,
                            "done": 1,
                            "total": 1,
                            "full_overview": True,
                            "image": image,
                        }
                    )
                else:
                    valid, errors, error_examples = self._run_flat_dense_chunks(
                        lambda x, y, width, height: pil_region_to_rgb(
                            slide.read_region((x, y), 0, (width, height))
                        )
                    )
            finally:
                slide.close()
        except Exception as exc:
            errors += 1
            error_examples.append(f"{type(exc).__name__}: {exc}")
        finally:
            self.signals.finished.emit(
                {
                    "token": self.token,
                    "valid": valid,
                    "errors": errors,
                    "error_examples": error_examples,
                    "cancelled": self.cancel_event.is_set(),
                    "dense_overview": valid > 0,
                }
            )

    def _run_tifffile(self) -> None:
        valid = 0
        errors = 0
        error_examples: List[str] = []
        try:
            if len(self.descriptor.level_dimensions) > 1:
                requested_downsample = max(
                    1.0,
                    self.descriptor.width / max(1, self.overview_size.width()),
                    self.descriptor.height / max(1, self.overview_size.height()),
                )
                level = best_pyramid_level(self.descriptor, requested_downsample)
                level_width, level_height = self.descriptor.level_dimensions[level]
                while (
                    level + 1 < len(self.descriptor.level_dimensions)
                    and level_width * level_height > 100_000_000
                ):
                    level += 1
                    level_width, level_height = self.descriptor.level_dimensions[level]
                rgb = read_tifffile_region_rgb(
                    self.descriptor.path,
                    level,
                    0,
                    0,
                    level_width,
                    level_height,
                )
                image = rgb_to_qimage(rgb).scaled(
                    self.overview_size,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation,
                )
                valid = 1
                self.signals.sample.emit(
                    {
                        "token": self.token,
                        "done": 1,
                        "total": 1,
                        "full_overview": True,
                        "image": image,
                    }
                )
            else:
                valid, errors, error_examples = self._run_flat_dense_chunks(
                    lambda x, y, width, height: read_tifffile_region_rgb(
                        self.descriptor.path, 0, x, y, width, height
                    )
                )
        except Exception as exc:
            errors += 1
            error_examples.append(f"{type(exc).__name__}: {exc}")
        finally:
            self.signals.finished.emit(
                {
                    "token": self.token,
                    "valid": valid,
                    "errors": errors,
                    "error_examples": error_examples,
                    "cancelled": self.cancel_event.is_set(),
                    "dense_overview": valid > 0,
                }
            )


class DetailSignals(QObject):
    finished = pyqtSignal(object)


class DetailWorker(QRunnable):
    """Render one visible region at approximately screen resolution."""

    def __init__(
        self,
        token: int,
        view_serial: int,
        descriptor: ImageDescriptor,
        selectors: Dict[str, int],
        relative_region: Tuple[int, int, int, int],
        target_size: QSize,
    ) -> None:
        super().__init__()
        self.token = token
        self.view_serial = view_serial
        self.descriptor = descriptor
        self.selectors = selectors
        self.relative_region = relative_region
        self.target_size = target_size
        self.signals = DetailSignals()

    def run(self) -> None:  # pragma: no cover - integration exercised with large images
        rel_x, rel_y, width, height = self.relative_region
        try:
            target_width = max(1, self.target_size.width())
            target_height = max(1, self.target_size.height())
            detail_image = None
            if self.descriptor.backend == "pillow":
                requested_downsample = max(
                    1.0,
                    width / target_width,
                    height / target_height,
                )
                rgb, scale = read_pillow_view_rgb(
                    self.descriptor, self.relative_region, requested_downsample
                )
                # Shrink to about screen size here, so panning stays smooth.
                shrink = min(
                    1.0,
                    target_width / max(1, rgb.shape[1]),
                    target_height / max(1, rgb.shape[0]),
                )
                if shrink < 0.75:
                    detail_image = rgb_to_qimage(rgb).scaled(
                        max(1, int(round(rgb.shape[1] * shrink))),
                        max(1, int(round(rgb.shape[0] * shrink))),
                        Qt.IgnoreAspectRatio,
                        Qt.SmoothTransformation,
                    )
                    scale *= shrink
            elif self.descriptor.backend == "openslide":
                if openslide is None:
                    raise RuntimeError("OpenSlide is not installed")
                slide = openslide.OpenSlide(str(self.descriptor.path))
                try:
                    requested_downsample = max(
                        1.0,
                        width / target_width,
                        height / target_height,
                    )
                    level = slide.get_best_level_for_downsample(requested_downsample)
                    downsample = float(slide.level_downsamples[level])
                    read_width = max(1, int(math.ceil(width / downsample)))
                    read_height = max(1, int(math.ceil(height / downsample)))
                    region = slide.read_region(
                        (rel_x, rel_y), level, (read_width, read_height)
                    )
                    rgb = pil_region_to_rgb(region)
                    scale = 1.0 / downsample
                finally:
                    slide.close()
            elif self.descriptor.backend == "tifffile":
                requested_downsample = max(
                    1.0,
                    width / target_width,
                    height / target_height,
                )
                level = best_pyramid_level(self.descriptor, requested_downsample)
                downsample = self.descriptor.level_downsamples[level]
                level_x = max(0, int(math.floor(rel_x / downsample)))
                level_y = max(0, int(math.floor(rel_y / downsample)))
                read_width = max(1, int(math.ceil(width / downsample)))
                read_height = max(1, int(math.ceil(height / downsample)))
                rgb = read_tifffile_region_rgb(
                    self.descriptor.path,
                    level,
                    level_x,
                    level_y,
                    read_width,
                    read_height,
                )
                scale = 1.0 / downsample
            else:
                reader = czi_reader(self.descriptor.path)
                scale = min(1.0, target_width / width, target_height / height)
                absolute_region = (
                    rel_x + self.descriptor.offset_x,
                    rel_y + self.descriptor.offset_y,
                    width,
                    height,
                )
                array = reader.read_mosaic(
                    region=absolute_region,
                    scale_factor=max(scale, 1e-6),
                    **self.selectors,
                )
                rgb = array_to_rgb(array, self.descriptor.pixel_type)
            self.signals.finished.emit(
                {
                    "token": self.token,
                    "view_serial": self.view_serial,
                    "region": self.relative_region,
                    "image": detail_image if detail_image is not None else rgb_to_qimage(rgb),
                    "scale": scale,
                }
            )
        except Exception as exc:
            self.signals.finished.emit(
                {
                    "token": self.token,
                    "view_serial": self.view_serial,
                    "region": self.relative_region,
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
            )


class DecodeCacheWorker(QRunnable):
    """Decode one large PNG or JPEG once into its decode cache, in the background."""

    def __init__(
        self,
        descriptor: ImageDescriptor,
        serial: int,
        skip_event: threading.Event,
        abort_event: threading.Event,
    ) -> None:
        super().__init__()
        self.descriptor = descriptor
        self.serial = serial
        # Set when the user has moved to another image before this job started.
        self.skip_event = skip_event
        # Set when the viewer closes; stops a running build.
        self.abort_event = abort_event
        self.signals = CropSignals()

    def run(self) -> None:  # pragma: no cover - image integration and filesystem I/O
        payload = {
            "path": str(self.descriptor.path),
            "cache": self.descriptor.decode_cache,
            "serial": self.serial,
        }
        if self.skip_event.is_set() or self.abort_event.is_set():
            payload["skipped"] = True
            self.signals.finished.emit(payload)
            return
        self.signals.progress.emit({**payload, "fraction": 0.0})
        try:
            record, built = build_decode_cache(
                self.descriptor,
                progress=lambda fraction: self.signals.progress.emit(
                    {**payload, "fraction": fraction}
                ),
                cancel=self.abort_event,
            )
            payload.update(record=record, built=built)
        except DecodeCancelled:
            payload["cancelled"] = True
        except Exception as exc:
            payload["error"] = f"{type(exc).__name__}: {exc}"
        self.signals.finished.emit(payload)


def read_original_region_rgb(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    relative_region: Tuple[int, int, int, int],
    reader: Optional[CziFile] = None,
) -> np.ndarray:
    """Read an exact level-0 rectangle as display-ready RGB pixels.

    Pass an open ``reader`` when reading many CZI regions in a row.
    """

    rel_x, rel_y, width, height = relative_region
    if descriptor.backend == "openslide":
        if openslide is None:
            raise RuntimeError("OpenSlide is not installed")
        slide = openslide.OpenSlide(str(descriptor.path))
        try:
            return pil_region_to_rgb(
                slide.read_region((rel_x, rel_y), 0, (width, height))
            )
        finally:
            slide.close()
    if descriptor.backend == "tifffile":
        return read_tifffile_region_rgb(
            descriptor.path, 0, rel_x, rel_y, width, height
        )
    if descriptor.backend == "pillow":
        return read_pillow_region_rgb(descriptor, relative_region)

    if reader is None:
        reader = czi_reader(descriptor.path)
    array = reader.read_mosaic(
        region=(
            rel_x + descriptor.offset_x,
            rel_y + descriptor.offset_y,
            width,
            height,
        ),
        scale_factor=1.0,
        background_color=(1.0, 1.0, 1.0),
        **selectors,
    )
    return array_to_rgb(array, descriptor.pixel_type)


def read_region_at_z(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    relative_region: Tuple[int, int, int, int],
    z_index: int,
    reader: Optional[CziFile] = None,
) -> np.ndarray:
    """Read a level-0 rectangle from one Z plane, other selectors unchanged."""

    plane_selectors = dict(selectors)
    plane_selectors["Z"] = int(z_index)
    return read_original_region_rgb(descriptor, plane_selectors, relative_region, reader)


# Module-level jobs, so worker processes can run them (see run_jobs).


def _overview_chunk_job(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    mosaic_region: Tuple[int, int, int, int],
    scale: float,
) -> np.ndarray:
    """One reduced-resolution overview chunk, read from the CZI pyramid."""

    array = czi_reader(descriptor.path).read_mosaic(
        region=mosaic_region,
        scale_factor=scale,
        background_color=(1.0, 1.0, 1.0),
        **selectors,
    )
    return array_to_rgb(array, descriptor.pixel_type)


def _plane_pixels_job(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    relative_region: Tuple[int, int, int, int],
    z_index: int,
) -> np.ndarray:
    return read_region_at_z(descriptor, selectors, relative_region, z_index)


def _plane_focus_job(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    relative_region: Tuple[int, int, int, int],
    z_index: int,
) -> float:
    """Focus score of one Z plane; only the number travels between processes."""

    return focus_measure(read_region_at_z(descriptor, selectors, relative_region, z_index))


def _binned_gray(rgb: np.ndarray) -> np.ndarray:
    """Luminance averaged over 2 x 2 pixels, which suppresses sensor noise."""

    gray = rgb.mean(axis=2, dtype=np.float32)
    height, width = gray.shape
    if height >= 2 and width >= 2:
        gray = gray[: height // 2 * 2, : width // 2 * 2]
        gray = gray.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))
    return gray


def focus_measure(rgb: np.ndarray) -> float:
    """Brenner gradient of the binned luminance; larger means sharper."""

    gray = _binned_gray(rgb)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    dx = gray[:, 2:] - gray[:, :-2]
    dy = gray[2:, :] - gray[:-2, :]
    return float((dx * dx).mean() + (dy * dy).mean())


def relative_scores(scores: Dict[int, float]) -> Dict[int, float]:
    """Scale focus scores so the sharpest plane is 1.0."""

    best = max(scores.values()) or 1.0
    return {z_index: round(value / best, 4) for z_index, value in scores.items()}


def score_z_planes(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    relative_region: Tuple[int, int, int, int],
    progress=None,
    windows: int = 4,
) -> Dict[int, float]:
    """Focus score of every Z plane of a region.

    Regions up to 2 megapixels (patches) are scored whole.  Larger ones are
    scored on up to ``windows`` windows of at most 1024 x 1024 pixels spread
    over the region, so the cost does not grow with the size of the selection.
    """

    planes = descriptor.z_planes()
    if not planes:
        raise ValueError("This image has no Z stack to search")
    rel_x, rel_y, width, height = relative_region
    if width * height <= 2_000_000:
        # A patch-sized region is cheaper to score whole than as overlapping
        # 1024-pixel windows.
        sample = [(0, 0, width, height)]
    else:
        sample = sampled_regions(width, height, windows)
    jobs = [
        (
            descriptor,
            selectors,
            (rel_x + window_x, rel_y + window_y, window_width, window_height),
            z_index,
        )
        for z_index in planes
        for window_x, window_y, window_width, window_height in sample
    ]
    def report(done: int, total: int) -> None:
        if progress is not None:
            progress(f"Scoring focus of {len(planes)} Z planes: {done}/{total} reads…")

    if progress is not None:
        progress(f"Scoring focus of {len(planes)} Z planes…")
    scores: Dict[int, float] = {z_index: 0.0 for z_index in planes}
    for job, value in zip(jobs, run_jobs(_plane_focus_job, jobs, report)):
        scores[job[3]] += value / len(sample)
    return scores


def block_focus_energy(rgb: np.ndarray, block: int) -> np.ndarray:
    """Mean squared gradient of the binned luminance in ``block``-pixel cells."""

    gray = _binned_gray(rgb)
    cell = max(1, block // 2)
    energy = np.zeros_like(gray)
    energy[:, 1:-1] += (gray[:, 2:] - gray[:, :-2]) ** 2
    energy[1:-1, :] += (gray[2:, :] - gray[:-2, :]) ** 2
    rows = -(-energy.shape[0] // cell)
    columns = -(-energy.shape[1] // cell)
    energy = np.pad(
        energy,
        ((0, rows * cell - energy.shape[0]), (0, columns * cell - energy.shape[1])),
        mode="edge",
    )
    return energy.reshape(rows, cell, columns, cell).mean(axis=(1, 3))


def _box_blur3(stack: np.ndarray) -> np.ndarray:
    """3 x 3 mean filter over the last two axes with edge replication."""

    padding = [(0, 0)] * (stack.ndim - 2) + [(1, 1), (1, 1)]
    padded = np.pad(stack.astype(np.float32), padding, mode="edge")
    rows, columns = stack.shape[-2:]
    total = np.zeros(stack.shape, dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            total += padded[..., dy : dy + rows, dx : dx + columns]
    return total / 9.0


def _median3(index_map: np.ndarray) -> np.ndarray:
    """3 x 3 median filter of an integer map with edge replication."""

    padded = np.pad(index_map, 1, mode="edge")
    rows, columns = index_map.shape
    neighbours = np.stack(
        [
            padded[dy : dy + rows, dx : dx + columns]
            for dy in range(3)
            for dx in range(3)
        ]
    )
    return np.median(neighbours, axis=0).astype(index_map.dtype)


def _linear_resize_matrix(output_size: int, input_size: int, block: int) -> np.ndarray:
    """Matrix that linearly interpolates cell-centre values to pixels."""

    position = (np.arange(output_size, dtype=np.float32) + 0.5) / block - 0.5
    position = np.clip(position, 0, input_size - 1)
    lower = np.floor(position).astype(np.int64)
    upper = np.minimum(lower + 1, input_size - 1)
    fraction = position - lower
    matrix = np.zeros((output_size, input_size), dtype=np.float32)
    rows = np.arange(output_size)
    matrix[rows, lower] += 1.0 - fraction
    matrix[rows, upper] += fraction
    return matrix


def extended_focus_region_rgb(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    relative_region: Tuple[int, int, int, int],
    progress=None,
    block: int = EXTENDED_FOCUS_BLOCK,
) -> Tuple[np.ndarray, dict]:
    """Merge the Z stack so each part of the region comes from its sharpest plane.

    Focus is gradient energy in ``block``-pixel cells.  Cells without
    structure (bare glass) follow the plane that is sharpest over the whole
    region, the per-cell choice is median filtered to remove isolated jumps,
    and planes are blended with smooth weights so no seams appear.
    """

    planes = descriptor.z_planes()
    if not planes:
        raise ValueError("This image has no Z stack to merge")
    _rel_x, _rel_y, width, height = relative_region
    keep_planes = width * height * 3 * len(planes) <= EXTENDED_FOCUS_MEMORY_BUDGET
    reader = czi_reader(descriptor.path)
    kept: Dict[int, np.ndarray] = {}
    energies = []
    if keep_planes and process_pool() is not None:
        if progress is not None:
            progress(f"Extended focus: reading {len(planes)} Z planes in parallel…")
        arrays = run_jobs(
            _plane_pixels_job,
            [(descriptor, selectors, relative_region, z_index) for z_index in planes],
        )
        for z_index, rgb in zip(planes, arrays):
            energies.append(block_focus_energy(rgb, block))
            kept[z_index] = rgb
    else:
        for position, z_index in enumerate(planes, start=1):
            if progress is not None:
                progress(
                    f"Extended focus: reading Z plane {z_index} ({position}/{len(planes)})…"
                )
            rgb = read_region_at_z(descriptor, selectors, relative_region, z_index, reader)
            energies.append(block_focus_energy(rgb, block))
            if keep_planes:
                kept[z_index] = rgb

    energy = _box_blur3(np.stack(energies))
    peak = energy.max(axis=0)
    textured = peak >= 0.15 * float(np.percentile(peak, 90))
    if not textured.any():
        textured[:] = True
    plane_totals = energy[:, textured].sum(axis=1)
    fallback = int(plane_totals.argmax())
    choice = energy.argmax(axis=0)
    choice[~textured] = fallback
    choice = _median3(choice)

    weights = (choice[None] == np.arange(len(planes))[:, None, None]).astype(np.float32)
    weights = _box_blur3(_box_blur3(weights))
    row_matrix = _linear_resize_matrix(height, weights.shape[1], block)
    column_matrix = _linear_resize_matrix(width, weights.shape[2], block).T
    merged = np.zeros((height, width, 3), dtype=np.float32)
    weight_total = np.zeros((height, width), dtype=np.float32)
    for position, z_index in enumerate(planes):
        if weights[position].max() <= 1e-3:
            kept.pop(z_index, None)
            continue
        if progress is not None:
            progress(f"Extended focus: blending Z plane {z_index}…")
        rgb = kept.pop(z_index, None)
        if rgb is None:
            rgb = read_region_at_z(descriptor, selectors, relative_region, z_index, reader)
        weight = row_matrix @ weights[position] @ column_matrix
        merged += rgb * weight[:, :, None]
        weight_total += weight
    merged /= np.maximum(weight_total, 1e-6)[:, :, None]

    cell_fractions = {
        str(z_index): round(float((choice == position).mean()), 4)
        for position, z_index in enumerate(planes)
        if (choice == position).any()
    }
    # Recorded for reference only: per-cell choices are noisy in dark or
    # low-texture cells, so the focus check uses the sharpest plane overall.
    at_edge = (choice == 0) | (choice == len(planes) - 1)
    info = {
        "planes_merged": planes,
        "cell_size_px": block,
        "fraction_of_cells_per_plane": cell_fractions,
        "edge_plane_fraction_of_textured_cells": round(
            float(at_edge[textured].mean()), 4
        ),
        "sharpest_plane_overall": planes[fallback],
        "plane_for_blank_areas": planes[fallback],
        "plane_focus_relative": {
            str(z_index): value
            for z_index, value in relative_scores(
                {z_index: float(plane_totals[i]) for i, z_index in enumerate(planes)}
            ).items()
        },
    }
    return np.clip(np.rint(merged), 0, 255).astype(np.uint8), info


def downsample_area_rgb(rgb: np.ndarray, factor: int) -> np.ndarray:
    """Shrink by an integer factor, averaging each factor x factor block."""

    if factor <= 1:
        return rgb
    height, width = rgb.shape[0] // factor, rgb.shape[1] // factor
    blocks = rgb[: height * factor, : width * factor].reshape(
        height, factor, width, factor, rgb.shape[2]
    )
    averaged = blocks.mean(axis=(1, 3), dtype=np.float32)
    return np.ascontiguousarray(np.clip(np.rint(averaged), 0, 255).astype(np.uint8))


def _area_average_axis(values: np.ndarray, edges: np.ndarray, axis: int) -> np.ndarray:
    """Average ``values`` between consecutive ``edges`` (in pixels) along ``axis``.

    A pixel straddling an edge contributes in proportion to its overlap, so
    non-integer shrink factors are exact area averages.
    """

    length = values.shape[axis]
    edges = np.clip(edges, 0.0, float(length))
    index = np.minimum(np.floor(edges).astype(np.int64), length - 1)
    fraction = edges - index
    zeros = np.zeros_like(np.take(values, [0], axis=axis), dtype=np.float64)
    cumulative = np.concatenate(
        [zeros, np.cumsum(values, axis=axis, dtype=np.float64)], axis=axis
    )
    shape = [1] * values.ndim
    shape[axis] = len(edges)
    integral = np.take(cumulative, index, axis=axis) + fraction.reshape(shape) * np.take(
        values, index, axis=axis
    )
    shape[axis] = len(edges) - 1
    return np.diff(integral, axis=axis) / np.diff(edges).reshape(shape)


def resize_area_rgb(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """Shrink ``rgb`` to ``width`` x ``height`` by exact area averaging."""

    source_height, source_width = rgb.shape[:2]
    if (source_width, source_height) == (width, height):
        return rgb
    if width > source_width or height > source_height:
        raise ValueError("Patches are only shrunk, never enlarged")
    factor_x = source_width / width
    factor_y = source_height / height
    if factor_x == factor_y and factor_x.is_integer():
        return downsample_area_rgb(rgb, int(factor_x))
    x_edges = np.arange(width + 1) * factor_x
    output = np.empty((height, width, rgb.shape[2]), dtype=np.uint8)
    # Bands of output rows keep the float working copy small for big selections.
    band = max(1, int(16_000_000 // (source_width * rgb.shape[2] * factor_y)))
    for start in range(0, height, band):
        stop = min(height, start + band)
        y0 = int(math.floor(start * factor_y))
        y1 = min(source_height, int(math.ceil(stop * factor_y)))
        rows = _area_average_axis(
            rgb[y0:y1], np.arange(start, stop + 1) * factor_y - y0, axis=0
        )
        averaged = _area_average_axis(rows, x_edges, axis=1)
        output[start:stop] = np.clip(np.rint(averaged), 0, 255).astype(np.uint8)
    return output


def source_pixels_per_output_pixel(
    pixel_size_um: Optional[float], options: ExportOptions
) -> float:
    """Source pixels per output pixel along each axis (1.0 keeps native pixels)."""

    target = options.target_pixel_size_um
    if target is None:
        return float(options.downsample)
    if not pixel_size_um:
        raise ValueError(
            f"This image has no pixel size, so it cannot be exported at {target:g} "
            "µm/px. Choose a Scale factor, or start the viewer with --pixel-size-um."
        )
    factor = target / pixel_size_um
    if abs(factor - 1.0) <= TARGET_PIXEL_SIZE_TOLERANCE:
        return 1.0
    if factor < 1.0:
        raise ValueError(
            f"This image has {pixel_size_um:.3f} µm pixels, coarser than {target:g} "
            "µm/px; patches are never enlarged."
        )
    return factor


def plan_export(width: int, height: int, factor: float) -> Tuple[int, int, int, int]:
    """Source and output sizes ``(sw, sh, ow, oh)`` for a selected rectangle.

    Integer factors trim the selection to whole blocks, so every output pixel
    averages a complete block; other factors round the output size.
    """

    if float(factor).is_integer():
        step = int(factor)
        source_width, source_height = width - width % step, height - height % step
        return source_width, source_height, source_width // step, source_height // step
    return (
        width,
        height,
        max(1, int(round(width / factor))),
        max(1, int(round(height / factor))),
    )


def patch_source_size(output_size: int, factor: float) -> int:
    """Source pixels per side of a square patch with ``output_size`` pixels."""

    return max(1, int(round(output_size * factor)))


def estimate_background_rgb(rgb: np.ndarray) -> Optional[Tuple[float, float, float]]:
    """Colour of empty glass in a low-resolution image of the whole slide.

    The fill outside scanned tiles (white) and pyramid padding (black) are
    ignored.  Glass is the most common brightness in the brighter half of the
    remaining pixels, which still holds when tissue covers most of the slide.
    """

    pixels = rgb.reshape(-1, 3)
    pixels = pixels[:: max(1, pixels.shape[0] // 2_000_000)]
    pixels = pixels[(pixels.min(axis=1) < 253) & (pixels.max(axis=1) > 40)]
    if pixels.shape[0] < 1000:
        return None
    pixels = pixels.astype(np.float32)
    brightness = pixels.mean(axis=1)
    histogram = np.bincount(brightness.astype(np.int64), minlength=256)
    histogram[: int(np.median(brightness))] = 0
    peak = int(histogram.argmax())
    glass = pixels[np.abs(brightness - peak) <= 6]
    return tuple(round(float(value), 1) for value in np.median(glass, axis=0))


def tissue_mask(rgb: np.ndarray, background: Sequence[float]) -> np.ndarray:
    """Pixels whose optical density relative to the glass shows stain."""

    glass = np.asarray(background, dtype=np.float32) + 1.0
    density = np.log(glass / (rgb.astype(np.float32) + 1.0))
    return density.max(axis=-1) > TISSUE_OPTICAL_DENSITY


def tissue_fraction(rgb: np.ndarray, background: Sequence[float]) -> float:
    """Fraction of a patch covered by tissue, judged on 8 x 8 pixel averages.

    Averaging first counts the small gaps between cells as tissue.
    """

    small = downsample_area_rgb(rgb, 8) if min(rgb.shape[:2]) >= 64 else rgb
    return float(tissue_mask(small, background).mean())


def outside_scan_fraction(rgb: np.ndarray) -> float:
    """Fraction of pure-white pixels, the fill outside scanned CZI tiles.

    Glass is never pure white in these scans (CZI 205-228, SVS about 242).
    """

    return float((rgb.min(axis=2) == 255).mean())


def white_balance_rgb(rgb: np.ndarray, background: Sequence[float]) -> np.ndarray:
    """Scale each channel so the slide's glass becomes neutral grey."""

    levels = np.arange(256, dtype=np.float32)
    balanced = np.empty_like(rgb)
    for channel, glass in enumerate(background):
        table = np.clip(np.rint(levels * (WHITE_BALANCE_TARGET / max(glass, 1.0))), 0, 255)
        balanced[..., channel] = table.astype(np.uint8)[rgb[..., channel]]
    return balanced


def qimage_to_rgb(image: QImage) -> np.ndarray:
    """Copy a QImage into an H x W x 3 uint8 RGB array."""

    image = image.convertToFormat(QImage.Format_RGB888)
    width, height = image.width(), image.height()
    pointer = image.constBits()
    pointer.setsize(image.bytesPerLine() * height)
    rows = np.frombuffer(pointer, dtype=np.uint8).reshape(height, image.bytesPerLine())
    return rows[:, : width * 3].reshape(height, width, 3).copy()


def overview_tissue_mask(overview: np.ndarray, background: Sequence[float]) -> np.ndarray:
    """Tissue in the overview, excluding scan-fill white and padding black."""

    scanned = (overview.min(axis=2) < 253) & (overview.max(axis=2) > 40)
    return tissue_mask(overview, background) & scanned


def tissue_windows(
    overview: np.ndarray,
    background: Sequence[float],
    image_size: Tuple[int, int],
    size: int,
    count: int,
) -> List[Tuple[int, int, int, int]]:
    """Up to ``count`` level-0 squares of ``size`` px, nearly all tissue.

    The squares are spread evenly over the tissue-covered cells of the
    overview, in reading order.
    """

    image_width, image_height = image_size
    scale = overview.shape[1] / image_width
    cell = max(1, int(round(size * scale)))
    rows, columns = overview.shape[0] // cell, overview.shape[1] // cell
    if rows == 0 or columns == 0:
        return []
    mask = overview_tissue_mask(overview, background)[: rows * cell, : columns * cell]
    coverage = mask.reshape(rows, cell, columns, cell).mean(axis=(1, 3))
    candidates = np.argwhere(coverage >= 0.8)
    if len(candidates) == 0:
        candidates = np.argwhere(coverage >= 0.5)
    if len(candidates) == 0:
        return []
    picks = np.unique(
        np.linspace(0, len(candidates) - 1, num=min(count, len(candidates))).round()
    ).astype(np.int64)
    windows = []
    for row, column in candidates[picks]:
        x = min(max(0, int(column * cell / scale)), max(0, image_width - size))
        y = min(max(0, int(row * cell / scale)), max(0, image_height - size))
        windows.append((x, y, min(size, image_width), min(size, image_height)))
    return windows


def describe_encoding(options: ExportOptions) -> str:
    quality = options.jpeg_quality
    if options.output_format == "tiff_lossless":
        return "TIFF, deflate + horizontal predictor (lossless)"
    if options.output_format == "tiff_jpeg":
        return f"TIFF, JPEG quality {quality}, YCbCr 4:4:4 (lossy)"
    if options.output_format == "png":
        return "PNG (lossless)"
    if imagecodecs is not None:
        return f"JPEG quality {quality}, 4:4:4 (lossy)"
    return f"JPEG quality {quality}, 4:2:0 (lossy, Qt encoder)"


def write_patch_image(
    path: Path,
    rgb: np.ndarray,
    options: ExportOptions,
    description: str,
    pixel_size_um: Optional[float],
) -> None:
    """Encode ``rgb`` to ``path`` in the format chosen in ``options``."""

    quality = int(options.jpeg_quality)
    if options.output_format in {"tiff_lossless", "tiff_jpeg"}:
        if tifffile is None:
            raise RuntimeError("tifffile is required to save TIFF patches")
        tiff_options = dict(
            photometric="rgb",
            bigtiff=rgb.nbytes >= 4_000_000_000,
            description=description,
            metadata=None,
        )
        if pixel_size_um:
            pixels_per_cm = 1e4 / pixel_size_um
            tiff_options.update(
                resolution=(pixels_per_cm, pixels_per_cm),
                resolutionunit="CENTIMETER",
            )
        if options.output_format == "tiff_lossless":
            tifffile.imwrite(
                path, rgb, compression="deflate", predictor=True, **tiff_options
            )
        else:
            # tifffile stores RGB JPEG tiles as YCbCr; (1, 1) keeps full-resolution
            # chroma so thin stained edges are not smeared.
            tifffile.imwrite(
                path,
                rgb,
                compression="jpeg",
                compressionargs={"level": quality},
                subsampling=(1, 1),
                tile=(512, 512),
                **tiff_options,
            )
        return
    if options.output_format == "jpeg" and imagecodecs is not None:
        path.write_bytes(imagecodecs.jpeg8_encode(rgb, level=quality, subsampling="444"))
        return
    if options.output_format in {"png", "jpeg"}:
        image = rgb_to_qimage(rgb)
        if pixel_size_um:
            dots_per_metre = int(round(1e6 / pixel_size_um))
            image.setDotsPerMeterX(dots_per_metre)
            image.setDotsPerMeterY(dots_per_metre)
        image_format = "PNG" if options.output_format == "png" else "JPEG"
        level = PNG_QT_QUALITY if image_format == "PNG" else quality
        if not image.save(str(path), image_format, level):
            raise RuntimeError(f"Qt could not encode {image_format}")
        return
    raise ValueError(f"Unknown output format: {options.output_format}")


def export_tag(options: ExportOptions, z_planes: Sequence[int], current_z: int) -> str:
    """Filename suffix that distinguishes exports made with other options."""

    parts = []
    if options.focus_mode == "best_plane" and len(z_planes) > 1:
        parts.append("zbest")
    elif options.focus_mode == "extended" and len(z_planes) > 1:
        parts.append("zedf")
    elif z_planes:
        parts.append(f"z{current_z}")
    if options.target_pixel_size_um is not None:
        parts.append(f"{options.target_pixel_size_um:.2f}um")
    else:
        parts.append(f"ds{options.downsample}")
    if options.white_balance:
        parts.append("wb")
    if options.output_format == "tiff_lossless":
        parts.append("lossless")
    elif options.output_format in {"tiff_jpeg", "jpeg"}:
        parts.append(f"jpgq{options.jpeg_quality}")
    return "_" + "_".join(parts)


def render_patch(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    relative_region: Tuple[int, int, int, int],
    focus_mode: str,
    progress=None,
) -> Tuple[np.ndarray, dict]:
    """Read a level-0 rectangle with the requested focus handling.

    Returns the RGB pixels and the focus details recorded in the JSON.
    """

    planes = descriptor.z_planes()
    if focus_mode == "best_plane" and len(planes) > 1:
        scores = score_z_planes(descriptor, selectors, relative_region, progress)
        z_used = max(scores, key=scores.get)
        if progress is not None:
            progress(f"Reading sharpest plane (Z {z_used})…")
        rgb = read_region_at_z(descriptor, selectors, relative_region, z_used)
        return rgb, {
            "z_plane_used": z_used,
            "z_focus_relative": {
                str(z_index): value for z_index, value in relative_scores(scores).items()
            },
            "focus_outside_stack": z_used in (planes[0], planes[-1]),
        }
    if focus_mode == "extended" and len(planes) > 1:
        rgb, focus_info = extended_focus_region_rgb(
            descriptor, selectors, relative_region, progress
        )
        return rgb, {
            "z_plane_used": None,
            "extended_focus": focus_info,
            "focus_outside_stack": focus_info["sharpest_plane_overall"]
            in (planes[0], planes[-1]),
        }
    if progress is not None:
        progress("Reading selected source pixels…")
    rgb = read_original_region_rgb(descriptor, selectors, relative_region)
    return rgb, {"z_plane_used": selectors.get("Z") if planes else None}


def export_patch(
    descriptor: ImageDescriptor,
    selectors: Dict[str, int],
    relative_region: Tuple[int, int, int, int],
    output_size: Tuple[int, int],
    options: ExportOptions,
    background: Optional[Tuple[float, float, float]],
    output_path: Path,
    metadata: dict,
    checks: Optional[TileChecks] = None,
    progress=None,
) -> dict:
    """Read, check, scale, colour-correct, and save one patch with its JSON.

    With ``checks`` a patch that fails a quality check is skipped and nothing
    is written.  Returns what happened, for the GUI and the tile CSV.
    """

    rgb, focus = render_patch(
        descriptor, selectors, relative_region, options.focus_mode, progress
    )
    _x, _y, width, height = relative_region
    if rgb.shape[:2] != (height, width):
        raise RuntimeError(
            "The source returned an unexpected crop size: "
            f"{rgb.shape[1]} × {rgb.shape[0]} instead of {width} × {height}"
        )
    quality = {"outside_scan_fraction": round(outside_scan_fraction(rgb), 4)}
    if background is not None:
        quality["tissue_fraction"] = round(tissue_fraction(rgb, background), 4)
    if "focus_outside_stack" in focus:
        quality["focus_outside_stack"] = bool(focus.pop("focus_outside_stack"))
    result = {
        "output_path": str(output_path),
        "region": tuple(relative_region),
        "z_plane_used": focus["z_plane_used"],
        "focus_mode": options.focus_mode,
        "quality": quality,
    }
    if checks is not None:
        if quality["outside_scan_fraction"] > MAX_OUTSIDE_SCAN:
            result["skipped"] = "outside scanned area"
        elif quality.get("tissue_fraction", 1.0) < checks.min_tissue:
            result["skipped"] = "too little tissue"
        elif checks.skip_out_of_focus and quality.get("focus_outside_stack"):
            result["skipped"] = "focus outside Z stack"
        if "skipped" in result:
            return result

    output_width, output_height = output_size
    if (output_width, output_height) != (width, height):
        if progress is not None:
            progress(f"Shrinking to {output_width:,} × {output_height:,} px by area averaging…")
        rgb = resize_area_rgb(rgb, output_width, output_height)
    if options.white_balance and background is not None:
        rgb = white_balance_rgb(rgb, background)

    metadata = copy.deepcopy(metadata)
    export = metadata["export"]
    if options.focus_mode in {"best_plane", "extended"} and len(descriptor.z_planes()) > 1:
        metadata["source_z_plane"] = focus["z_plane_used"]
    export.update(focus)
    export["output_width"] = int(rgb.shape[1])
    export["output_height"] = int(rgb.shape[0])
    if descriptor.pixel_size_um:
        export["output_pixel_size_um"] = round(
            descriptor.pixel_size_um * width / rgb.shape[1], 5
        )
    export["white_balance"] = {
        "applied": bool(options.white_balance and background is not None),
        "glass_rgb": list(background) if background is not None else None,
        "glass_maps_to": WHITE_BALANCE_TARGET,
    }
    export["quality"] = quality
    result["output_size"] = (int(rgb.shape[1]), int(rgb.shape[0]))
    result["metadata_path"] = str(_write_patch_files(output_path, rgb, options, metadata))
    return result


def _write_patch_files(
    output_path: Path, rgb: np.ndarray, options: ExportOptions, metadata: dict
) -> Path:
    """Write the image and its coordinates JSON; neither appears half-written."""

    image_tmp = output_path.with_name(f".{output_path.name}.{os.getpid()}.part")
    metadata_path = output_path.with_name(f"{output_path.stem}_coordinates.json")
    metadata_tmp = metadata_path.with_name(f".{metadata_path.name}.{os.getpid()}.part")
    try:
        write_patch_image(
            image_tmp,
            rgb,
            options,
            json.dumps(metadata, indent=2),
            metadata["export"].get("output_pixel_size_um"),
        )
        metadata_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        os.replace(image_tmp, output_path)
        os.replace(metadata_tmp, metadata_path)
    except BaseException:
        for temporary in (image_tmp, metadata_tmp):
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return metadata_path


def _export_tile_job(job: dict) -> dict:
    """export_patch() for one tile in a worker process; errors become results."""

    try:
        return export_patch(**job)
    except Exception as exc:
        return {
            "output_path": str(job["output_path"]),
            "region": tuple(job["relative_region"]),
            "error": f"{type(exc).__name__}: {exc}",
        }


class CropSignals(QObject):
    progress = pyqtSignal(object)
    finished = pyqtSignal(object)


class FocusScanWorker(QRunnable):
    """Find the sharpest Z plane of one region without blocking the GUI."""

    def __init__(
        self,
        descriptor: ImageDescriptor,
        selectors: Dict[str, int],
        relative_region: Tuple[int, int, int, int],
    ) -> None:
        super().__init__()
        self.descriptor = descriptor
        self.selectors = selectors
        self.relative_region = relative_region
        self.signals = CropSignals()

    def run(self) -> None:  # pragma: no cover - image integration
        payload = {"path": str(self.descriptor.path), "scene": self.descriptor.scene}
        try:
            scores = score_z_planes(
                self.descriptor,
                self.selectors,
                self.relative_region,
                self.signals.progress.emit,
            )
            payload["best_z"] = max(scores, key=scores.get)
            payload["scores"] = relative_scores(scores)
        except Exception as exc:
            payload["error"] = f"{type(exc).__name__}: {exc}"
        self.signals.finished.emit(payload)


class CropWorker(QRunnable):
    """Read, focus, scale, and save one selected patch."""

    def __init__(
        self,
        descriptor: ImageDescriptor,
        selectors: Dict[str, int],
        relative_region: Tuple[int, int, int, int],
        output_size: Tuple[int, int],
        output_path: Path,
        metadata: dict,
        options: ExportOptions = ExportOptions(),
        background: Optional[Tuple[float, float, float]] = None,
    ) -> None:
        super().__init__()
        self.job = dict(
            descriptor=descriptor,
            selectors=selectors,
            relative_region=relative_region,
            output_size=output_size,
            options=options,
            background=background,
            output_path=output_path,
            metadata=metadata,
        )
        self.signals = CropSignals()

    def run(self) -> None:  # pragma: no cover - image integration and filesystem I/O
        try:
            result = export_patch(**self.job, progress=self.signals.progress.emit)
        except Exception as exc:
            result = {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        self.signals.finished.emit(result)


class FocusSurveyWorker(QRunnable):
    """Find the Z plane that is sharpest over several tissue areas."""

    def __init__(
        self,
        token: int,
        descriptor: ImageDescriptor,
        selectors: Dict[str, int],
        regions: Sequence[Tuple[int, int, int, int]],
    ) -> None:
        super().__init__()
        self.token = token
        self.descriptor = descriptor
        self.selectors = selectors
        self.regions = list(regions)
        self.signals = CropSignals()

    def run(self) -> None:  # pragma: no cover - image integration
        payload: dict = {"token": self.token}
        try:
            planes = self.descriptor.z_planes()
            jobs = [
                (self.descriptor, self.selectors, region, z_index)
                for region in self.regions
                for z_index in planes
            ]
            per_region: Dict[Tuple[int, int, int, int], Dict[int, float]] = {}
            for job, value in zip(jobs, run_jobs(_plane_focus_job, jobs)):
                per_region.setdefault(job[2], {})[job[3]] = value
            relative = [relative_scores(scores) for scores in per_region.values()]
            median = {
                z_index: round(float(np.median([r[z_index] for r in relative])), 3)
                for z_index in planes
            }
            payload.update(
                best_z=max(median, key=median.get),
                median_relative=median,
                areas=len(relative),
            )
        except Exception as exc:
            payload["error"] = f"{type(exc).__name__}: {exc}"
        self.signals.finished.emit(payload)


TILE_CSV_COLUMNS = (
    "patch_file",
    "status",
    "reason",
    "x",
    "y",
    "width",
    "height",
    "output_width",
    "output_height",
    "z_plane_used",
    "tissue_fraction",
    "outside_scan_fraction",
    "focus_outside_stack",
)


class TileBatchWorker(QRunnable):
    """Export many tiles, several at a time in worker processes."""

    def __init__(
        self,
        jobs: Sequence[dict],
        csv_path: Path,
        skipped_beforehand: int,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self.jobs = list(jobs)
        self.csv_path = csv_path
        self.skipped_beforehand = skipped_beforehand
        self.cancel_event = cancel_event
        self.signals = CropSignals()

    def run(self) -> None:  # pragma: no cover - image integration and filesystem I/O
        results: List[dict] = []
        counts: Dict[str, int] = {}

        def record(result: dict) -> None:
            results.append(result)
            if "error" in result:
                key = "error"
            else:
                key = result.get("skipped", "saved")
            counts[key] = counts.get(key, 0) + 1
            self.signals.progress.emit(
                {"done": len(results), "total": len(self.jobs), "counts": dict(counts)}
            )

        remaining = iter(self.jobs)
        pool = process_pool()
        if pool is not None:
            pending = set()
            try:
                # A bounded queue keeps memory flat and lets Cancel act quickly.
                while True:
                    while not self.cancel_event.is_set() and len(pending) < 2 * WORKER_COUNT:
                        job = next(remaining, None)
                        if job is None:
                            break
                        pending.add(pool.submit(_export_tile_job, job))
                    if not pending:
                        break
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        record(future.result())
            except BrokenProcessPool:
                discard_process_pool()
                done_paths = {result["output_path"] for result in results}
                remaining = iter(
                    [job for job in self.jobs if str(job["output_path"]) not in done_paths]
                )
        for job in remaining:
            if self.cancel_event.is_set():
                break
            record(_export_tile_job(job))

        csv_error = None
        try:
            with self.csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(TILE_CSV_COLUMNS)
                for result in sorted(results, key=lambda r: (r["region"][1], r["region"][0])):
                    quality = result.get("quality", {})
                    output_size = result.get("output_size", ("", ""))
                    if "error" in result:
                        status, reason = "error", result["error"]
                    elif "skipped" in result:
                        status, reason = "skipped", result["skipped"]
                    else:
                        status, reason = "saved", ""
                    writer.writerow(
                        (
                            Path(result["output_path"]).name if status == "saved" else "",
                            status,
                            reason,
                            *result["region"],
                            *output_size,
                            result.get("z_plane_used", ""),
                            quality.get("tissue_fraction", ""),
                            quality.get("outside_scan_fraction", ""),
                            quality.get("focus_outside_stack", ""),
                        )
                    )
        except OSError as exc:
            csv_error = f"{type(exc).__name__}: {exc}"
        self.signals.finished.emit(
            {
                "counts": counts,
                "read": len(results),
                "total": len(self.jobs),
                "skipped_beforehand": self.skipped_beforehand,
                "cancelled": self.cancel_event.is_set(),
                "csv_path": str(self.csv_path),
                "csv_error": csv_error,
                "errors": [r["error"] for r in results if "error" in r][:3],
            }
        )


class LargeImageCanvas(QWidget):
    """World-coordinate canvas with a dense overview and lazy detail layer."""

    viewport_changed = pyqtSignal(object)
    cursor_moved = pyqtSignal(object)
    selection_changed = pyqtSignal(object)
    # A click without dragging in crop mode, in world coordinates.
    point_clicked = pyqtSignal(object)
    # A click without dragging outside crop mode while an overlay is shown
    # (Spatial transcriptomics tab), in world coordinates.
    view_clicked = pyqtSignal(object)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(600, 450)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        # Keyboard focus lets the arrow and page keys move the view.
        self.setFocusPolicy(Qt.StrongFocus)
        self.setCursor(Qt.OpenHandCursor)

        self.world_width = 1.0
        self.world_height = 1.0
        self.view_rect = QRectF(0, 0, 1, 1)
        # Canvas pixels per image pixel, and the view a resize recomputes:
        # "fit" (whole image), "fill" (the image covers the canvas), or None
        # to keep the zoom.
        self.view_scale = 0.0
        self.view_mode: Optional[str] = None
        self.overview = QImage()
        self.detail = QImage()
        self.detail_rect = QRectF()
        self.drag_origin: Optional[QPoint] = None
        self.drag_view_origin = QRectF()
        self.crop_mode = False
        self.selection_anchor: Optional[QPointF] = None
        self.selection_press_pos: Optional[QPoint] = None
        self.selection_rect = QRectF()
        self.minimum_view_width = 128.0
        self.minimum_view_height = 128.0
        # Drawn over the image in the Spatial transcriptomics tab (SpotOverlay);
        # None in the Patches tab, which then paints exactly as before.
        self.overlay = None

    def set_world(self, width: int, height: int, overview: QImage) -> None:
        self.world_width = float(max(1, width))
        self.world_height = float(max(1, height))
        self.overview = overview
        self.detail = QImage()
        self.detail_rect = QRectF()
        self.clear_selection()
        # Slides open filling the canvas.  The signal tells the viewer which
        # region is visible, so it can render it in detail when small enough.
        self.fill_canvas()
        self.update()

    def set_overview(self, image: QImage) -> None:
        self.overview = image
        self.update()

    def set_detail(self, image: QImage, region: Tuple[int, int, int, int]) -> None:
        self.detail = image
        self.detail_rect = QRectF(*region)
        self.update()

    def clear_detail(self) -> None:
        self.detail = QImage()
        self.detail_rect = QRectF()
        self.update()

    def set_crop_mode(self, enabled: bool) -> None:
        self.crop_mode = bool(enabled)
        self.drag_origin = None
        self.selection_anchor = None
        self.setCursor(Qt.CrossCursor if self.crop_mode else Qt.OpenHandCursor)
        self.update()

    def clear_selection(self) -> None:
        self.selection_anchor = None
        self.selection_rect = QRectF()
        self.selection_changed.emit(None)
        self.update()

    def set_selection(self, region: Tuple[int, int, int, int]) -> None:
        self.selection_anchor = None
        self.selection_rect = QRectF(*region).intersected(
            QRectF(0, 0, self.world_width, self.world_height)
        )
        self.selection_changed.emit(self.selected_pixel_region())
        self.update()

    def selected_pixel_region(self) -> Optional[Tuple[int, int, int, int]]:
        if not self.selection_rect.isValid() or self.selection_rect.isEmpty():
            return None
        x0 = max(0, int(math.floor(self.selection_rect.left())))
        y0 = max(0, int(math.floor(self.selection_rect.top())))
        x1 = min(int(self.world_width), int(math.ceil(self.selection_rect.right())))
        y1 = min(int(self.world_height), int(math.ceil(self.selection_rect.bottom())))
        if x1 <= x0 or y1 <= y0:
            return None
        return x0, y0, x1 - x0, y1 - y0

    def _view_area(self) -> QRectF:
        """The part of the canvas the image is drawn into."""

        return QRectF(self.rect()).adjusted(3, 3, -3, -3)

    def image_destination_rect(self) -> QRectF:
        if self.width() <= 0 or self.height() <= 0 or self.view_rect.height() <= 0:
            return QRectF()
        widget_rect = self._view_area()
        view_aspect = self.view_rect.width() / self.view_rect.height()
        widget_aspect = widget_rect.width() / max(1.0, widget_rect.height())
        if widget_aspect > view_aspect:
            height = widget_rect.height()
            width = height * view_aspect
        else:
            width = widget_rect.width()
            height = width / view_aspect
        result = QRectF(0, 0, width, height)
        result.moveCenter(widget_rect.center())
        return result

    def widget_to_world(self, point: QPointF) -> Optional[QPointF]:
        destination = self.image_destination_rect()
        if destination.isEmpty() or not destination.contains(point):
            return None
        x_fraction = (point.x() - destination.left()) / destination.width()
        y_fraction = (point.y() - destination.top()) / destination.height()
        return QPointF(
            self.view_rect.left() + x_fraction * self.view_rect.width(),
            self.view_rect.top() + y_fraction * self.view_rect.height(),
        )

    def widget_to_world_clamped(self, point: QPointF) -> Optional[QPointF]:
        destination = self.image_destination_rect()
        if destination.isEmpty():
            return None
        clamped = QPointF(
            min(max(point.x(), destination.left()), destination.right()),
            min(max(point.y(), destination.top()), destination.bottom()),
        )
        x_fraction = (clamped.x() - destination.left()) / destination.width()
        y_fraction = (clamped.y() - destination.top()) / destination.height()
        return QPointF(
            min(
                self.world_width,
                max(0.0, self.view_rect.left() + x_fraction * self.view_rect.width()),
            ),
            min(
                self.world_height,
                max(0.0, self.view_rect.top() + y_fraction * self.view_rect.height()),
            ),
        )

    def world_to_widget_rect(self, world_rect: QRectF) -> QRectF:
        destination = self.image_destination_rect()
        if destination.isEmpty():
            return QRectF()
        return QRectF(
            destination.left()
            + (world_rect.left() - self.view_rect.left())
            / self.view_rect.width()
            * destination.width(),
            destination.top()
            + (world_rect.top() - self.view_rect.top())
            / self.view_rect.height()
            * destination.height(),
            world_rect.width() / self.view_rect.width() * destination.width(),
            world_rect.height() / self.view_rect.height() * destination.height(),
        )

    def _scale_limits(self) -> Tuple[float, float, float]:
        """Fit, fill, and largest scale, in canvas pixels per image pixel."""

        area = self._view_area()
        width_ratio = area.width() / self.world_width
        height_ratio = area.height() / self.world_height
        fill = max(width_ratio, height_ratio)
        largest = max(
            fill,
            min(
                area.width() / self.minimum_view_width,
                area.height() / self.minimum_view_height,
            ),
        )
        return min(width_ratio, height_ratio), fill, largest

    def _set_view(self, scale: float, center: QPointF) -> None:
        """Show the image at ``scale`` around ``center`` (image coordinates).

        The view covers as much of the canvas as the image reaches, so zooming
        in on a narrow strip widens it until it fills the canvas.  The scale
        stays between the whole-image fit and the largest zoom.
        """

        area = self._view_area()
        if area.width() <= 0 or area.height() <= 0:
            return
        fit, _fill, largest = self._scale_limits()
        self.view_scale = min(max(scale, fit), largest)
        width = min(self.world_width, area.width() / self.view_scale)
        height = min(self.world_height, area.height() / self.view_scale)
        self.view_rect = QRectF(
            center.x() - width / 2.0,
            center.y() - height / 2.0,
            width,
            height,
        )
        self._clamp_view()

    def fit_to_image(self, emit_signal: bool = True) -> None:
        """Show the whole image."""

        self.view_mode = "fit"
        self._set_view(0.0, QPointF(self.world_width / 2.0, self.world_height / 2.0))
        self.update()
        if emit_signal:
            self.viewport_changed.emit(QRectF(self.view_rect))

    def fill_canvas(self, emit_signal: bool = True) -> None:
        """Cover the canvas with the image, from its top and centred sideways.

        A tall image fills the width and is moved up and down; a wide one
        fills the height.
        """

        self.view_mode = "fill"
        self._set_view(self._scale_limits()[1], QPointF(self.world_width / 2.0, 0.0))
        self.update()
        if emit_signal:
            self.viewport_changed.emit(QRectF(self.view_rect))

    def zoom_by(self, factor: float) -> None:
        """Scale the visible image region by ``factor`` (below 1 zooms in)."""

        if factor <= 0:
            return
        self.view_mode = None
        self._set_view(self.view_scale / factor, self.view_rect.center())
        self.update()
        self.viewport_changed.emit(QRectF(self.view_rect))

    def zoom_at(self, position: QPointF, factor: float) -> None:
        """Magnify by ``factor`` and keep the image point under ``position``."""

        anchor = self.widget_to_world_clamped(position)
        if anchor is None or factor <= 0:
            return
        fit, _fill, largest = self._scale_limits()
        scale = min(max(self.view_scale * factor, fit), largest)
        center = self._view_area().center()
        self.view_mode = None
        self._set_view(
            scale,
            QPointF(
                anchor.x() + (center.x() - position.x()) / scale,
                anchor.y() + (center.y() - position.y()) / scale,
            ),
        )
        self.update()
        self.viewport_changed.emit(QRectF(self.view_rect))

    def pan_by(self, dx: float, dy: float) -> None:
        """Move the view by ``dx``, ``dy`` canvas pixels (positive: right, down)."""

        if self.view_scale <= 0:
            return
        previous = QRectF(self.view_rect)
        self.view_rect.translate(dx / self.view_scale, dy / self.view_scale)
        self._clamp_view()
        if self.view_rect != previous:
            self.update()
            self.viewport_changed.emit(QRectF(self.view_rect))

    def focus_region(self, region: QRectF, margin: float = 2.0) -> None:
        area = self._view_area()
        self.view_mode = None
        self._set_view(
            min(
                area.width() / max(1.0, region.width() * margin),
                area.height() / max(1.0, region.height() * margin),
            ),
            region.center(),
        )
        self.update()
        self.viewport_changed.emit(QRectF(self.view_rect))

    def _refit_view(self) -> None:
        """Recompute the view for a resized canvas.

        Fit and fill views are recomputed for the new size, and other views
        keep their zoom.  The relative scroll position is kept, so a view at
        the top of the image stays at the top.
        """

        previous = QRectF(self.view_rect)
        if self.view_mode == "fit":
            scale = 0.0
        elif self.view_mode == "fill":
            scale = self._scale_limits()[1]
        else:
            scale = self.view_scale
        self._set_view(scale, previous.center())
        spare_width = self.world_width - previous.width()
        if spare_width > 1e-6:
            self.view_rect.moveLeft(
                previous.left() / spare_width * (self.world_width - self.view_rect.width())
            )
        spare_height = self.world_height - previous.height()
        if spare_height > 1e-6:
            self.view_rect.moveTop(
                previous.top() / spare_height * (self.world_height - self.view_rect.height())
            )
        self._clamp_view()

    def _clamp_view(self) -> None:
        if self.view_rect.width() >= self.world_width:
            self.view_rect.setLeft(0.0)
            self.view_rect.setWidth(self.world_width)
        else:
            if self.view_rect.left() < 0:
                self.view_rect.moveLeft(0)
            if self.view_rect.right() > self.world_width:
                self.view_rect.moveRight(self.world_width)

        if self.view_rect.height() >= self.world_height:
            self.view_rect.setTop(0.0)
            self.view_rect.setHeight(self.world_height)
        else:
            if self.view_rect.top() < 0:
                self.view_rect.moveTop(0)
            if self.view_rect.bottom() > self.world_height:
                self.view_rect.moveBottom(self.world_height)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(238, 238, 238))
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        destination = self.image_destination_rect()
        if destination.isEmpty():
            return

        painter.fillRect(destination, QColor(255, 255, 255))
        if not self.overview.isNull():
            source = QRectF(
                self.view_rect.left() / self.world_width * self.overview.width(),
                self.view_rect.top() / self.world_height * self.overview.height(),
                self.view_rect.width() / self.world_width * self.overview.width(),
                self.view_rect.height() / self.world_height * self.overview.height(),
            )
            painter.drawImage(destination, self.overview, source)

        if not self.detail.isNull() and self.detail_rect.isValid():
            intersection = self.detail_rect.intersected(self.view_rect)
            if intersection.isValid() and not intersection.isEmpty():
                source = QRectF(
                    (intersection.left() - self.detail_rect.left())
                    / self.detail_rect.width()
                    * self.detail.width(),
                    (intersection.top() - self.detail_rect.top())
                    / self.detail_rect.height()
                    * self.detail.height(),
                    intersection.width() / self.detail_rect.width() * self.detail.width(),
                    intersection.height() / self.detail_rect.height() * self.detail.height(),
                )
                painter.drawImage(self.world_to_widget_rect(intersection), self.detail, source)

        if self.overlay is not None:
            self.overlay.paint(painter, self, destination)

        painter.setPen(QPen(QColor(61, 174, 233), 2))
        painter.drawRect(destination)

        selected = self.selected_pixel_region()
        # With an overlay (Spatial transcriptomics tab) the overlay outlines the
        # selection itself, without shading the spots around it.
        if (
            selected is not None
            and self.overlay is None
            and QRectF(*selected).intersects(self.view_rect)
        ):
            selection_widget = self.world_to_widget_rect(QRectF(*selected))
            painter.save()
            painter.setClipRect(destination)
            shade = QRegion(destination.toAlignedRect()).subtracted(
                QRegion(selection_widget.toAlignedRect())
            )
            painter.setClipRegion(shade, Qt.IntersectClip)
            painter.fillRect(destination, QColor(10, 22, 35, 95))
            painter.restore()
            painter.save()
            painter.setClipRect(destination)
            painter.setPen(QPen(QColor(39, 205, 172), 3, Qt.SolidLine))
            painter.setBrush(QColor(39, 205, 172, 32))
            painter.drawRect(selection_widget)
            painter.setBrush(QColor(239, 255, 251))
            for corner in (
                selection_widget.topLeft(),
                selection_widget.topRight(),
                selection_widget.bottomLeft(),
                selection_widget.bottomRight(),
            ):
                painter.drawRect(QRectF(corner.x() - 4, corner.y() - 4, 8, 8))
            painter.restore()

            selection_label = (
                f"x {selected[0]:,}  y {selected[1]:,}  •  "
                f"{selected[2]:,} × {selected[3]:,} px"
            )
            painter.setFont(QFont("Sans Serif", 10, QFont.DemiBold))
            label_rect = painter.boundingRect(
                QRectF(), Qt.AlignLeft, selection_label
            ).adjusted(-8, -5, 8, 5)
            label_left = min(
                max(destination.left() + 8, selection_widget.left()),
                destination.right() - label_rect.width() - 8,
            )
            label_top = selection_widget.bottom() + 7
            if label_top + label_rect.height() > destination.bottom() - 8:
                label_top = selection_widget.top() - label_rect.height() - 7
            if label_top < destination.top() + 8:
                # The selection is taller than the view: label it at the bottom.
                label_top = destination.bottom() - label_rect.height() - 8
            label_rect.moveTopLeft(QPointF(label_left, label_top))
            painter.fillRect(label_rect, QColor(11, 32, 47, 225))
            painter.setPen(QColor(119, 242, 214))
            painter.drawText(label_rect, Qt.AlignCenter, selection_label)

        painter.setFont(QFont("Sans Serif", 10))
        painter.setPen(QColor(235, 235, 235))
        source_scale = min(
            destination.width() / max(1.0, self.view_rect.width()),
            destination.height() / max(1.0, self.view_rect.height()),
        )
        # Relative to the whole-image fit, so the fill view reads above 1×.
        zoom = source_scale / max(1e-12, self._scale_limits()[0])
        if 0.95 <= source_scale <= 1.05:
            pixel_label = "1:1 original pixels"
        elif source_scale < 1.0:
            pixel_label = f"{source_scale * 100:.1f}% source resolution"
        else:
            pixel_label = f"{source_scale * 100:.0f}% pixel magnification"
        label = f"{zoom:.1f}× navigation zoom  |  {pixel_label}"
        # The labels sit in the canvas corners, not the image's, so a narrow
        # image cannot make them overlap.
        area = self._view_area()
        label_rect = painter.boundingRect(QRectF(), Qt.AlignLeft, label).adjusted(-6, -3, 6, 3)
        label_rect.moveTopLeft(area.topLeft() + QPointF(10, 10))
        painter.fillRect(label_rect, QColor(0, 0, 0, 155))
        painter.drawText(label_rect, Qt.AlignCenter, label)

        if self.crop_mode:
            mode_label = "CROP MODE  •  CLICK TO PLACE A PATCH  •  DRAG TO SELECT"
            painter.setFont(QFont("Sans Serif", 9, QFont.Bold))
            mode_rect = painter.boundingRect(
                QRectF(), Qt.AlignLeft, mode_label
            ).adjusted(-9, -5, 9, 5)
            mode_rect.moveTopRight(area.topRight() + QPointF(-10, 10))
            if mode_rect.left() < label_rect.right() + 8:
                mode_rect.moveTop(label_rect.bottom() + 6)
            painter.fillRect(mode_rect, QColor(19, 133, 112, 235))
            painter.setPen(QColor(255, 255, 255))
            painter.drawText(mode_rect, Qt.AlignCenter, mode_label)

    def wheelEvent(self, event) -> None:
        # A two-finger swipe on a trackpad (or Magic Mouse) arrives in scroll
        # phases and pans, as scrolling does elsewhere on the Mac.  A mouse
        # wheel, or a swipe with ⌘ (Ctrl) held, zooms at the cursor.
        if event.phase() != Qt.NoScrollPhase and not (
            event.modifiers() & Qt.ControlModifier
        ):
            delta = QPointF(event.pixelDelta())
            if delta.isNull():
                delta = QPointF(event.angleDelta()) / 2.0
            self.pan_by(-delta.x(), -delta.y())
            event.accept()
            return
        steps = event.angleDelta().y() / 120.0
        if steps:
            self.zoom_at(QPointF(event.pos()), math.pow(0.78, -steps))
        event.accept()

    def event(self, event) -> bool:
        # Pinching on a trackpad zooms at the fingers.
        if (
            event.type() == QEvent.NativeGesture
            and event.gestureType() == Qt.ZoomNativeGesture
        ):
            self.zoom_at(event.localPos(), 1.0 + event.value())
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event) -> None:
        # Arrow keys step through the image, Page Up/Down move by most of a
        # screen, and Home/End jump to the top and bottom.
        area = self._view_area()
        whole_height = self.world_height * self.view_scale
        moves = {
            Qt.Key_Left: (-area.width() / 8.0, 0.0),
            Qt.Key_Right: (area.width() / 8.0, 0.0),
            Qt.Key_Up: (0.0, -area.height() / 8.0),
            Qt.Key_Down: (0.0, area.height() / 8.0),
            Qt.Key_PageUp: (0.0, -area.height() * 0.9),
            Qt.Key_PageDown: (0.0, area.height() * 0.9),
            Qt.Key_Home: (0.0, -whole_height),
            Qt.Key_End: (0.0, whole_height),
        }
        if event.key() not in moves:
            super().keyPressEvent(event)
            return
        self.pan_by(*moves[event.key()])
        event.accept()

    def mousePressEvent(self, event) -> None:
        inside = self.image_destination_rect().contains(event.pos())
        if event.button() == Qt.LeftButton and self.crop_mode and inside:
            world = self.widget_to_world(QPointF(event.pos()))
            if world is None:
                return
            self.selection_anchor = world
            self.selection_press_pos = event.pos()
            self.selection_rect = QRectF(world, world)
            self.selection_changed.emit(None)
            self.update()
            event.accept()
            return
        can_pan = event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and not self.crop_mode
        )
        if can_pan and inside:
            self.drag_origin = event.pos()
            self.drag_view_origin = QRectF(self.view_rect)
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        world = self.widget_to_world(QPointF(event.pos()))
        if world is not None:
            self.cursor_moved.emit((world.x(), world.y()))
        if self.selection_anchor is not None and (event.buttons() & Qt.LeftButton):
            endpoint = self.widget_to_world_clamped(QPointF(event.pos()))
            if endpoint is not None:
                self.selection_rect = QRectF(
                    self.selection_anchor, endpoint
                ).normalized().intersected(
                    QRectF(0, 0, self.world_width, self.world_height)
                )
                self.selection_changed.emit(self.selected_pixel_region())
                self.update()
            event.accept()
            return
        if self.drag_origin is None or not (event.buttons() & Qt.LeftButton):
            if self.drag_origin is None or not (event.buttons() & Qt.MiddleButton):
                return
        destination = self.image_destination_rect()
        if destination.isEmpty():
            return
        delta = event.pos() - self.drag_origin
        dx = -delta.x() / destination.width() * self.drag_view_origin.width()
        dy = -delta.y() / destination.height() * self.drag_view_origin.height()
        self.view_rect = QRectF(self.drag_view_origin)
        self.view_rect.translate(dx, dy)
        self._clamp_view()
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self.selection_anchor is not None:
            anchor = self.selection_anchor
            self.selection_anchor = None
            moved = event.pos() - (self.selection_press_pos or event.pos())
            if moved.manhattanLength() < 4:
                # A click: the viewer places a patch of the chosen size here.
                self.selection_rect = QRectF()
                self.update()
                self.point_clicked.emit((anchor.x(), anchor.y()))
                event.accept()
                return
            selected = self.selected_pixel_region()
            if selected is None or selected[2] < 2 or selected[3] < 2:
                self.selection_rect = QRectF()
                selected = None
            elif selected is not None:
                self.selection_rect = QRectF(*selected)
            self.selection_changed.emit(selected)
            self.setCursor(Qt.CrossCursor)
            self.update()
            event.accept()
            return
        if event.button() in (Qt.LeftButton, Qt.MiddleButton) and self.drag_origin is not None:
            press = self.drag_origin
            self.drag_origin = None
            self.setCursor(Qt.CrossCursor if self.crop_mode else Qt.OpenHandCursor)
            if (
                self.overlay is not None
                and event.button() == Qt.LeftButton
                and (event.pos() - press).manhattanLength() < 4
            ):
                # A click on the overlay (a spot), not a drag.
                world = self.widget_to_world(QPointF(event.pos()))
                if world is not None:
                    self.view_clicked.emit((world.x(), world.y()))
                if self.view_rect == self.drag_view_origin:
                    event.accept()
                    return
            self.viewport_changed.emit(QRectF(self.view_rect))
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        if self.crop_mode:
            return
        anchor = self.widget_to_world(QPointF(event.pos()))
        if anchor is None:
            return
        region = QRectF(anchor.x() - 800, anchor.y() - 600, 1600, 1200)
        self.focus_region(region, margin=2.0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refit_view()
        QTimer.singleShot(0, lambda: self.viewport_changed.emit(QRectF(self.view_rect)))


# --- Spatial transcriptomics tab (10x Visium) ---------------------------------
#
# Nothing here runs until the "Spatial transcriptomics" tab is first opened.
# Spot pixel coordinates (pxl_col_in_fullres = x, pxl_row_in_fullres = y) are
# in the full-resolution image's own pixel grid, the grid of every patch.

VISIUM_CACHE_FORMAT = "GeneST Visium cache v1"
VISIUM_PREP_SCRIPT = Path(__file__).resolve().with_name("gene_st_visium_prep.py")
VISIUM_POSITION_COLUMNS = (
    "barcode",
    "in_tissue",
    "array_row",
    "array_col",
    "pxl_row_in_fullres",
    "pxl_col_in_fullres",
)
VISIUM_FULLRES_SUFFIXES = (".jpg", ".jpeg", ".tif", ".tiff", ".png", ".btf")
# 10x defines spot_diameter_fullres for a 65 µm circle; the capture spots
# themselves are 55 µm across, and that is the size drawn.
VISIUM_REFERENCE_DIAMETER_UM = 65.0
VISIUM_SPOT_DIAMETER_UM = 55.0
# How a Visium sample relates to the open image, best first.
VISIUM_MATCH_ORDER = {"identical": 0, "same_dimensions": 1, "consistent": 2, "mismatch": 3}
# Exit code of gene_st_visium_prep.py when a package it needs is missing.
VISIUM_PREP_MISSING_EXIT = 3
ST_COLOR_MODES = (
    ("clusters", "Clusters"),
    ("gene", "Gene expression"),
    ("total_counts", "QC: total counts"),
    ("n_genes_by_counts", "QC: genes detected"),
    ("pct_counts_mt", "QC: % mitochondrial"),
)
ST_QC_LABELS = {
    "total_counts": "total counts",
    "n_genes_by_counts": "genes detected",
    "pct_counts_mt": "% mitochondrial",
}
ST_COLORMAPS = ("viridis", "magma", "inferno", "plasma", "cividis", "Reds", "YlOrRd")
ST_POSITIONS_COLOR = QColor(64, 224, 208)
ST_NO_DATA_COLOR = QColor(150, 162, 170)


def default_st_cache_dir() -> Path:
    """~/Library/Caches/gene_st_large_czi_viewer/visium (~/.cache/... off macOS)."""

    return default_decode_cache_dir().parent / "visium"


def st_cache_dir() -> Path:
    return ST_CACHE_DIR if ST_CACHE_DIR is not None else default_st_cache_dir()


def scanpy_python() -> Path:
    return SCANPY_PYTHON if SCANPY_PYTHON is not None else DEFAULT_SCANPY_PYTHON


def path_is_inside(path: Path, folder: Path) -> bool:
    """True when ``path`` is ``folder`` or inside it, compared case-insensitively."""

    text = os.path.abspath(str(path)).lower().rstrip(os.sep) + os.sep
    root = os.path.abspath(str(folder)).lower().rstrip(os.sep) + os.sep
    return text.startswith(root)


def visium_cache_key(sample_dir: Path) -> str:
    """Cache folder name of a sample: its name and a hash of its path.

    gene_st_visium_prep.py (sample_cache_key) uses the same rule.
    """

    resolved = Path(os.path.abspath(os.path.expanduser(str(sample_dir))))
    text = str(resolved)
    if sys.platform in ("darwin", "win32"):
        # Case-insensitive file systems: one cache however the path is typed.
        text = text.lower()
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    name = resolved.parent.name if resolved.name.lower() == "outs" else resolved.name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:60] or "sample"
    return f"{name}-{digest}"


def visium_sample_layout(folder: Path) -> dict:
    """Paths of the Space Ranger files of one sample (the folder is only read)."""

    folder = Path(os.path.abspath(os.path.expanduser(str(folder))))
    for base in (folder, folder / "outs"):
        if (base / "spatial").is_dir() and (base / "filtered_feature_bc_matrix.h5").is_file():
            break
    else:
        raise ValueError(
            f"{folder} is not a Space Ranger output folder: it needs "
            "filtered_feature_bc_matrix.h5 and spatial/ (directly or in outs/)"
        )
    spatial = base / "spatial"
    layout = {
        "sample_dir": base,
        "name": base.parent.name if base.name.lower() == "outs" else base.name,
        "filtered_h5": base / "filtered_feature_bc_matrix.h5",
        "scalefactors": spatial / "scalefactors_json.json",
        "positions": None,
        "positions_header": None,
        "hires_image": spatial / "tissue_hires_image.png",
    }
    if (spatial / "tissue_positions.csv").is_file():
        layout["positions"] = spatial / "tissue_positions.csv"
        layout["positions_header"] = True
    elif (spatial / "tissue_positions_list.csv").is_file():
        layout["positions"] = spatial / "tissue_positions_list.csv"
        layout["positions_header"] = False
    else:
        raise ValueError(
            f"{spatial} has neither tissue_positions.csv nor tissue_positions_list.csv"
        )
    if not layout["scalefactors"].is_file():
        raise ValueError(f"{layout['scalefactors']} is missing")
    if not layout["hires_image"].is_file():
        layout["hires_image"] = None
    return layout


def visium_fullres_images(sample_dir: Path) -> List[Path]:
    """Image files of more than 1 MB directly in a sample folder."""

    found: List[Path] = []
    try:
        entries = sorted(os.scandir(sample_dir), key=lambda entry: entry.name)
    except OSError:
        return found
    for entry in entries:
        if entry.name.startswith(".") or not entry.is_file():
            continue
        if Path(entry.name).suffix.lower() in VISIUM_FULLRES_SUFFIXES:
            try:
                if entry.stat().st_size > 1_000_000:
                    found.append(Path(entry.path))
            except OSError:
                pass
    return found


def read_visium_positions(path: Path, has_header: bool) -> dict:
    """Barcode, in_tissue, array row and column, and x/y of every spot of a positions file."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row]
    if not rows:
        raise ValueError(f"{path.name} is empty")
    columns = list(VISIUM_POSITION_COLUMNS)
    first = rows[0]
    header = has_header or (
        len(first) > 1 and not re.fullmatch(r"-?\d+(\.0+)?", first[1].strip())
    )
    if header:
        names = [name.strip() for name in first]
        missing = [name for name in columns if name not in names]
        if missing:
            raise ValueError(f"{path.name} lacks the columns {missing}")
        order = [names.index(name) for name in columns]
        rows = rows[1:]
    else:
        if len(first) != len(columns):
            raise ValueError(f"{path.name} has {len(first)} columns instead of {len(columns)}")
        order = list(range(len(columns)))
    barcodes = np.array([row[order[0]] for row in rows], dtype=object)
    values = np.array([[float(row[index]) for index in order[1:]] for row in rows])
    return {
        "barcode": barcodes,
        "in_tissue": values[:, 0].astype(np.int64) == 1,
        "array_row": values[:, 1].astype(np.int64),
        "array_col": values[:, 2].astype(np.int64),
        "y": values[:, 3],
        "x": values[:, 4],
    }


def image_header_size(path: Path) -> Tuple[int, int]:
    """Width and height of an image file, read from its header."""

    if path.suffix.lower() in {".tif", ".tiff", ".btf"}:
        if tifffile is None:
            raise RuntimeError("tifffile is needed to read a TIFF header")
        with tifffile.TiffFile(path) as image:
            page = image.pages[0]
            return int(page.imagewidth), int(page.imagelength)
    with pillow_open(path) as image:
        return int(image.size[0]), int(image.size[1])


def files_sampled_equal(
    first: Path, second: Path, size: int, blocks: int = 16, block_size: int = 1 << 16
) -> bool:
    """True when two files of ``size`` bytes agree at evenly spread sample blocks."""

    last = max(0, size - block_size)
    offsets = sorted({0, last} | {int(i * last / max(1, blocks - 1)) for i in range(blocks)})
    with first.open("rb") as handle_a, second.open("rb") as handle_b:
        for offset in offsets:
            handle_a.seek(offset)
            handle_b.seek(offset)
            if handle_a.read(block_size) != handle_b.read(block_size):
                return False
    return True


def find_visium_samples(
    image_path: Path, max_depth: int = 3, max_folders: int = 4000, seconds: float = 8.0
) -> List[dict]:
    """Space Ranger sample folders in the image's folder and its parent, max_depth levels down."""

    started = time.monotonic()
    seen: set = set()
    found: Dict[str, dict] = {}
    visited = 0
    roots = [image_path.parent]
    parent = image_path.parent.parent
    # A drive, the file system root or the home folder is too wide to search.
    if parent != image_path.parent and not os.path.ismount(parent) and parent != Path.home():
        roots.append(parent)
    for root in roots:
        root_text = os.path.abspath(str(root))
        base_depth = root_text.rstrip(os.sep).count(os.sep)
        for folder, subfolders, files in os.walk(root_text):
            key = os.path.abspath(folder).lower()
            if key in seen:
                subfolders[:] = []
                continue
            seen.add(key)
            visited += 1
            if visited > max_folders or time.monotonic() - started > seconds:
                return list(found.values())
            names = set(subfolders)
            subfolders[:] = sorted(
                name for name in subfolders if not name.startswith((".", "__pycache__"))
            )
            if folder.rstrip(os.sep).count(os.sep) - base_depth >= max_depth:
                subfolders[:] = []
            if "spatial" in names and "filtered_feature_bc_matrix.h5" in files:
                try:
                    layout = visium_sample_layout(Path(folder))
                except (OSError, ValueError):
                    continue
                found.setdefault(str(layout["sample_dir"]).lower(), layout)
    return list(found.values())


def match_visium_sample(descriptor: ImageDescriptor, layout: dict) -> dict:
    """Check that a Visium sample's spot coordinates belong to this image.

    "identical": the sample folder holds this very image (same size, same
    dimensions, equal bytes at 16 places).  "same_dimensions": an image of
    the same dimensions but another file.  "consistent": no full-resolution
    image in the folder, but this image's size matches the hires image and its
    scale factor.  Spots are drawn only when "ok" is true; a sample whose
    image dimensions differ is refused.
    """

    width, height = descriptor.width, descriptor.height
    name = layout["name"]
    result = {"layout": layout, "name": name, "ok": False, "status": "mismatch", "warning": None}
    scalefactors = json.loads(Path(layout["scalefactors"]).read_text(encoding="utf-8"))
    positions = read_visium_positions(Path(layout["positions"]), bool(layout["positions_header"]))
    result["scalefactors"] = scalefactors
    result["positions"] = positions
    xs, ys = positions["x"], positions["y"]
    inside = bool(len(xs)) and (
        xs.min() >= 0 and ys.min() >= 0 and xs.max() < width and ys.max() < height
    )
    hires_ok = None
    scale = scalefactors.get("tissue_hires_scalef")
    if layout["hires_image"] is not None and scale:
        hires_width, hires_height = image_header_size(Path(layout["hires_image"]))
        hires_ok = (
            abs(hires_width - width * float(scale)) <= 2.0
            and abs(hires_height - height * float(scale)) <= 2.0
        )
    identical = None
    same_dimensions = None
    other_sizes = []
    for image in visium_fullres_images(Path(layout["sample_dir"])):
        try:
            size = image.stat().st_size
            dimensions = image_header_size(image)
        except Exception:
            continue
        if dimensions != (width, height):
            other_sizes.append(f"{image.name} is {dimensions[0]:,} × {dimensions[1]:,} px")
            continue
        if size == descriptor.file_size and files_sampled_equal(image, descriptor.path, size):
            identical = image
            break
        same_dimensions = same_dimensions or image
    if identical is not None:
        result["status"] = "identical"
        result["message"] = (
            f"{name}: its full-resolution image {identical.name} is this file (same size, "
            f"{human_bytes(descriptor.file_size)}; same {width:,} × {height:,} px; equal "
            "bytes at 16 places)."
        )
    elif same_dimensions is not None:
        # Scans from one scanner often share their dimensions, so this is no
        # evidence of a match: never chosen automatically, only after a warning.
        result["status"] = "same_dimensions"
        result["message"] = (
            f"{name}: its full-resolution image {same_dimensions.name} has this image's "
            f"{width:,} × {height:,} px but is another file "
            f"({human_bytes(same_dimensions.stat().st_size)}, this image "
            f"{human_bytes(descriptor.file_size)})."
        )
        result["warning"] = (
            f"The sample's own image, {same_dimensions.name}, is a different file with the "
            "same dimensions, so these spots probably belong to another tissue section. "
            "Draw them only if this image is a copy of that one (for example re-encoded), "
            "and check that they sit on the tissue."
        )
    elif other_sizes:
        result["message"] = (
            f"{name} belongs to another image: {other_sizes[0]}, this image is "
            f"{width:,} × {height:,} px."
        )
    elif hires_ok:
        result["status"] = "consistent"
        result["message"] = (
            f"{name}: no full-resolution image in its folder; this image's size matches "
            "its hires image and scale factor."
        )
        result["warning"] = (
            "The sample folder holds no full-resolution image to compare, so this is "
            "not proven to be the image the spots were placed on; check that they sit on "
            "the tissue."
        )
    else:
        result["message"] = (
            f"{name} does not match this image: its hires image and scale factor imply "
            f"another size than {width:,} × {height:,} px."
            if hires_ok is False
            else f"{name}: nothing shows that its spots belong to this image."
        )
    if result["status"] != "mismatch":
        if inside:
            result["ok"] = True
        else:
            result["status"] = "mismatch"
            result["message"] += " But its spot positions fall outside this image."
    return result


def detect_visium_samples(descriptor: ImageDescriptor) -> List[dict]:
    """Every Visium sample near the image, checked against it, best match first.

    Only "identical" and "consistent" samples are offered as this image's;
    the others are reported as belonging to other images.
    """

    matches = []
    for layout in find_visium_samples(descriptor.path):
        try:
            matches.append(match_visium_sample(descriptor, layout))
        except Exception as exc:
            matches.append(
                {
                    "layout": layout,
                    "name": layout["name"],
                    "ok": False,
                    "status": "mismatch",
                    "message": f"{layout['name']} could not be read: {exc}",
                    "warning": None,
                }
            )
    matches.sort(key=lambda item: (VISIUM_MATCH_ORDER.get(item["status"], 9), item["name"]))
    return matches


def visium_cache_status(cache_dir: Path) -> Tuple[Optional[dict], str]:
    """The meta.json of a usable cache, or None and the reason it cannot be used."""

    try:
        meta = json.loads((cache_dir / "meta.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "no analysis cache yet"
    except (OSError, ValueError) as exc:
        return None, f"the analysis cache could not be read ({exc})"
    if meta.get("format") != VISIUM_CACHE_FORMAT:
        return None, "the analysis cache was made by another version"
    for name, record in (meta.get("sources") or {}).items():
        try:
            stat = Path(record["path"]).stat()
        except (OSError, KeyError, TypeError):
            return None, f"its source file ({name}) is missing"
        if stat.st_size != record.get("size") or stat.st_mtime_ns != record.get("mtime_ns"):
            return None, f"{Path(record['path']).name} changed after the cache was made"
    files = meta.get("files") or {}
    for key in ("spots", "expression", "genes", "colors"):
        if not files.get(key) or not (cache_dir / str(files[key])).is_file():
            return None, "the analysis cache is incomplete"
    return meta, "ready"


def read_patch_rectangles(
    folder: Path, descriptor: ImageDescriptor
) -> Tuple[List[dict], List[str]]:
    """Exported patches of this image in a folder, from v3 JSONs and patch_coords.txt.

    Only reads.  A coordinates JSON counts when its source image has this
    image's name and dimensions; patch_coords.txt (old selector) records no
    source, so its rectangles are taken when they fit inside this image.
    """

    rectangles: List[dict] = []
    other = unreadable = outside = 0
    notes: List[str] = []
    entries = sorted(
        (entry for entry in os.scandir(folder) if entry.is_file() and not entry.name.startswith(".")),
        key=lambda entry: entry.name,
    )
    for entry in entries:
        if entry.name.endswith("_coordinates.json"):
            try:
                record = json.loads(Path(entry.path).read_text(encoding="utf-8"))
                crop = record["crop_relative_to_image"]
                dimensions = record["source_dimensions"]
                region = tuple(int(crop[key]) for key in ("x", "y", "width", "height"))
            except (OSError, ValueError, KeyError, TypeError):
                unreadable += 1
                continue
            if not str(record.get("schema", "")).startswith("GeneST patch export"):
                unreadable += 1
                continue
            source_name = Path(str(record.get("source_image", ""))).name
            if (
                (int(dimensions.get("width", -1)), int(dimensions.get("height", -1)))
                != (descriptor.width, descriptor.height)
                or source_name.lower() != descriptor.path.name.lower()
            ):
                other += 1
                continue
            output = record.get("output_image")
            label = Path(str(output)).name if output else entry.name[: -len("_coordinates.json")]
            rectangles.append(
                {"name": label, "rect": region, "kind": "v3", "source": "coordinates JSON (v3)"}
            )
        elif entry.name.lower() == "patch_coords.txt":
            try:
                lines = Path(entry.path).read_text(encoding="utf-8").split("\n")
            except OSError:
                unreadable += 1
                continue
            header = lines[0].split() if lines else []
            try:
                columns = {name: header.index(name) for name in ("patch_name", "xmin", "ymin", "xmax", "ymax")}
            except ValueError:
                unreadable += 1
                continue
            for line in lines[1:]:
                parts = line.split()
                if len(parts) < len(header):
                    continue
                try:
                    x0, y0, x1, y1 = (int(float(parts[columns[key]])) for key in ("xmin", "ymin", "xmax", "ymax"))
                except ValueError:
                    unreadable += 1
                    continue
                if x0 < 0 or y0 < 0 or x1 > descriptor.width or y1 > descriptor.height or x1 <= x0 or y1 <= y0:
                    outside += 1
                    continue
                rectangles.append(
                    {
                        "name": parts[columns["patch_name"]],
                        "rect": (x0, y0, x1 - x0, y1 - y0),
                        "kind": "old",
                        "source": "patch_coords.txt (old selector, no source image recorded)",
                    }
                )
    if other:
        notes.append(f"{other} coordinates JSON(s) belong to another image")
    if outside:
        notes.append(f"{outside} patch_coords.txt row(s) fall outside this image")
    if unreadable:
        notes.append(f"{unreadable} file(s) or row(s) could not be read")
    return rectangles, notes


def colormap_colors(name: str) -> List[QColor]:
    """256 colours of a matplotlib colormap (a grey ramp if matplotlib is missing)."""

    try:
        from matplotlib import colormaps

        rgba = colormaps[name](np.linspace(0.0, 1.0, 256))
    except Exception:
        ramp = np.linspace(0.15, 1.0, 256)
        rgba = np.column_stack([ramp, ramp, ramp, np.ones(256)])
    return [QColor.fromRgbF(float(r), float(g), float(b), 1.0) for r, g, b, _a in rgba]


def color_icon(color: QColor, size: int = 12) -> QIcon:
    pixmap = QPixmap(size, size)
    pixmap.fill(color)
    return QIcon(pixmap)


def _cluster_sort_key(label: str):
    return (0, int(label), "") if label.isdigit() else (1, 0, label)


class VisiumData:
    """The spots of one Visium sample: positions only, or the full analysis cache."""

    def __init__(self) -> None:
        self.name = ""
        self.cache_dir: Optional[Path] = None
        self.meta: dict = {}
        self.barcodes = np.empty(0, dtype=object)
        self.x = np.empty(0)
        self.y = np.empty(0)
        self.in_tissue = np.empty(0, dtype=bool)
        self.in_matrix = np.empty(0, dtype=bool)
        self.array_row = np.empty(0, dtype=np.int64)
        self.array_col = np.empty(0, dtype=np.int64)
        self.qc: Dict[str, np.ndarray] = {}
        # key -> label, values (one per spot, "" without a cluster), categories,
        # colors {category: "#rrggbb"}, sizes, markers {category: [rows]}.
        self.clusterings: Dict[str, dict] = {}
        self.genes: List[str] = []
        self.gene_lookup: Dict[str, int] = {}
        self.gene_spots = np.empty(0, dtype=np.int64)
        self.indptr: Optional[np.ndarray] = None
        self.indices: Optional[np.ndarray] = None
        self.values: Optional[np.ndarray] = None
        self.spot_diameter_px = 0.0

    @property
    def has_expression(self) -> bool:
        return self.indptr is not None

    @staticmethod
    def spot_diameter(scalefactors: dict) -> float:
        """The 55 µm spot diameter in full-resolution pixels."""

        return (
            float(scalefactors.get("spot_diameter_fullres", 0.0))
            * VISIUM_SPOT_DIAMETER_UM
            / VISIUM_REFERENCE_DIAMETER_UM
        )

    @classmethod
    def from_positions(cls, match: dict) -> "VisiumData":
        data = cls()
        positions = match["positions"]
        data.name = match["name"]
        data.barcodes = positions["barcode"]
        data.x = positions["x"].astype(np.float64)
        data.y = positions["y"].astype(np.float64)
        data.in_tissue = positions["in_tissue"].astype(bool)
        data.in_matrix = np.zeros(len(data.x), dtype=bool)
        data.array_row = positions["array_row"]
        data.array_col = positions["array_col"]
        data.spot_diameter_px = cls.spot_diameter(match["scalefactors"])
        return data

    @classmethod
    def load_cache(cls, cache_dir: Path, meta: dict) -> "VisiumData":
        """Read a cache written by gene_st_visium_prep.py (numpy and csv only)."""

        data = cls()
        files = meta["files"]
        data.cache_dir = cache_dir
        data.meta = meta
        data.name = str(meta.get("sample_name") or cache_dir.name)
        with (cache_dir / files["spots"]).open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))

        def numbers(column: str) -> np.ndarray:
            return np.array(
                [float(row[column]) if row.get(column) not in (None, "") else np.nan for row in rows]
            )

        data.barcodes = np.array([row["barcode"] for row in rows], dtype=object)
        data.x = numbers("x")
        data.y = numbers("y")
        data.in_tissue = numbers("in_tissue") == 1
        data.in_matrix = numbers("in_matrix") == 1
        data.array_row = numbers("array_row").astype(np.int64)
        data.array_col = numbers("array_col").astype(np.int64)
        for column in ST_QC_LABELS:
            data.qc[column] = numbers(column)
        colors = json.loads((cache_dir / files["colors"]).read_text(encoding="utf-8"))
        marker_files = files.get("markers") or {}
        for key, info in (meta.get("clusterings") or {}).items():
            values = np.array([row.get(key) or "" for row in rows], dtype=object)
            palette = colors.get(key) or {}
            categories = list(palette) or sorted(set(values) - {""}, key=_cluster_sort_key)
            markers: Dict[str, List[dict]] = {}
            marker_path = cache_dir / str(marker_files.get(key, ""))
            if marker_files.get(key) and marker_path.is_file():
                with marker_path.open("r", encoding="utf-8", newline="") as handle:
                    for row in csv.DictReader(handle):
                        markers.setdefault(str(row["cluster"]), []).append(row)
            data.clusterings[key] = {
                "label": str(info.get("label", key)),
                "values": values,
                "categories": categories,
                "colors": palette,
                "sizes": {
                    category: int(np.count_nonzero(values == category)) for category in categories
                },
                "markers": markers,
            }
        with (cache_dir / files["genes"]).open("r", encoding="utf-8", newline="") as handle:
            gene_rows = list(csv.DictReader(handle, delimiter="\t"))
        data.genes = [row["gene"] for row in gene_rows]
        data.gene_spots = np.array([int(row.get("n_spots") or 0) for row in gene_rows])
        for index, gene in enumerate(data.genes):
            data.gene_lookup.setdefault(gene.lower(), index)
        with np.load(cache_dir / files["expression"], allow_pickle=False) as matrix:
            layout = matrix["format"].item()
            layout = layout.decode() if isinstance(layout, bytes) else str(layout)
            shape = tuple(int(value) for value in matrix["shape"])
            if layout != "csc" or shape != (len(rows), len(data.genes)):
                raise ValueError(
                    f"{files['expression']} is a {layout} matrix of {shape}, expected csc "
                    f"of {(len(rows), len(data.genes))}"
                )
            data.indptr = np.asarray(matrix["indptr"], dtype=np.int64)
            data.indices = np.asarray(matrix["indices"])
            data.values = np.asarray(matrix["data"], dtype=np.float32)
        data.spot_diameter_px = float(
            meta.get("spot_diameter_fullres_55um") or cls.spot_diameter(meta.get("scalefactors") or {})
        )
        return data

    def gene_values(self, index: int) -> np.ndarray:
        """log1p(CP10k) of one gene for every spot; NaN outside the filtered matrix."""

        values = np.zeros(len(self.x), dtype=np.float64)
        if self.indptr is not None:
            start, end = int(self.indptr[index]), int(self.indptr[index + 1])
            values[self.indices[start:end]] = self.values[start:end]
        values[~self.in_matrix] = np.nan
        return values

    def spot_top_genes(self, spot: int, count: int = 8) -> List[Tuple[str, float]]:
        """The genes with the highest values in one spot."""

        if self.indptr is None:
            return []
        positions = np.flatnonzero(self.indices == spot)
        if not len(positions):
            return []
        columns = np.searchsorted(self.indptr, positions, side="right") - 1
        values = self.values[positions]
        order = np.argsort(values, kind="stable")[::-1][:count]
        return [(self.genes[int(columns[i])], float(values[i])) for i in order]

    def approximate_counts(self, spot: int, value: float) -> Optional[int]:
        """Counts behind a log1p(CP10k) value: expm1(value) x spot total / 10,000."""

        total = self.qc.get("total_counts", np.empty(0))
        if spot >= len(total) or not np.isfinite(total[spot]):
            return None
        return int(round(math.expm1(value) * float(total[spot]) / 1e4))


class StTaskSignals(QObject):
    finished = pyqtSignal(object)


class StTaskWorker(QRunnable):
    """Run one function of the Spatial transcriptomics tab off the GUI thread."""

    def __init__(self, token: int, function, *args) -> None:
        super().__init__()
        self.token = token
        self.function = function
        self.args = args
        self.signals = StTaskSignals()

    def run(self) -> None:  # pragma: no cover - file I/O
        payload: dict = {"token": self.token}
        try:
            payload["result"] = self.function(*self.args)
        except Exception as exc:
            payload["error"] = f"{type(exc).__name__}: {exc}"
            payload["traceback"] = traceback.format_exc()
        self.signals.finished.emit(payload)


class SpotOverlay:
    """Visium spots, patch rectangles and a legend, drawn by the canvas in the ST tab."""

    def __init__(self) -> None:
        self.data: Optional[VisiumData] = None
        self.palette: List[QColor] = []
        # Per spot: an index into palette, -1 not drawn, -2 drawn as a grey ring (no data).
        self.palette_index = np.empty(0, dtype=np.int32)
        self.hidden = False
        self.outline_only = False
        self.opacity = 0.8
        self.selected: Optional[int] = None
        self.rectangles: List[dict] = []
        self.show_rectangles = True
        self.selected_rectangle: Optional[int] = None
        # The current selection of the Patches tab, drawn as a dashed outline.
        self.patch_selection: Optional[Tuple[int, int, int, int]] = None
        self.legend: Optional[dict] = None

    def radius(self) -> float:
        return self.data.spot_diameter_px / 2.0 if self.data is not None else 0.0

    def drawn(self) -> np.ndarray:
        if self.data is None or len(self.palette_index) != len(self.data.x):
            return np.zeros(0, dtype=bool)
        return self.palette_index != -1

    def spot_at(self, x: float, y: float, tolerance: float = 0.0) -> Optional[int]:
        """The drawn spot under an image point, within its radius or ``tolerance``."""

        if self.data is None or self.hidden:
            return None
        drawn = np.flatnonzero(self.drawn())
        if not len(drawn):
            return None
        distance = np.hypot(self.data.x[drawn] - x, self.data.y[drawn] - y)
        nearest = int(np.argmin(distance))
        if distance[nearest] <= max(self.radius(), tolerance):
            return int(drawn[nearest])
        return None

    def paint(self, painter: QPainter, canvas: "LargeImageCanvas", destination: QRectF) -> None:
        view = canvas.view_rect
        if view.width() <= 0 or view.height() <= 0 or destination.isEmpty():
            return
        scale_x = destination.width() / view.width()
        scale_y = destination.height() / view.height()
        painter.save()
        painter.setClipRect(destination)
        painter.setRenderHint(QPainter.Antialiasing, True)
        data = self.data
        drawn = self.drawn()
        if data is not None and not self.hidden and len(drawn):
            radius = self.radius()
            x, y = data.x, data.y
            visible = (
                drawn
                & (x >= view.left() - radius)
                & (x <= view.right() + radius)
                & (y >= view.top() - radius)
                & (y <= view.bottom() + radius)
            )
            spots = np.flatnonzero(visible)
            if len(spots):
                keys = self.palette_index[spots]
                order = np.argsort(keys, kind="stable")
                spots = spots[order]
                keys = keys[order]
                centres_x = destination.left() + (x[spots] - view.left()) * scale_x
                centres_y = destination.top() + (y[spots] - view.top()) * scale_y
                r = max(0.8, radius * scale_x)
                line = max(1.0, min(4.0, r * 0.18))
                painter.setOpacity(self.opacity)
                current = None
                for key, cx, cy in zip(keys.tolist(), centres_x.tolist(), centres_y.tolist()):
                    if key != current:
                        current = key
                        if key == -2:
                            painter.setPen(QPen(ST_NO_DATA_COLOR, max(1.0, line * 0.7)))
                            painter.setBrush(Qt.NoBrush)
                        elif self.outline_only:
                            painter.setPen(QPen(self.palette[key], line))
                            painter.setBrush(Qt.NoBrush)
                        else:
                            painter.setPen(Qt.NoPen)
                            painter.setBrush(self.palette[key])
                    painter.drawEllipse(QPointF(cx, cy), r, r)
                painter.setOpacity(1.0)
        if data is not None and self.selected is not None and 0 <= self.selected < len(data.x):
            r = max(3.0, self.radius() * scale_x) + 3.0
            centre = QPointF(
                destination.left() + (data.x[self.selected] - view.left()) * scale_x,
                destination.top() + (data.y[self.selected] - view.top()) * scale_y,
            )
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(QColor(0, 0, 0, 210), 4))
            painter.drawEllipse(centre, r, r)
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.drawEllipse(centre, r, r)
        self._paint_rectangles(painter, canvas, destination)
        painter.restore()
        self._paint_legend(painter, destination)

    def _paint_rectangles(self, painter: QPainter, canvas: "LargeImageCanvas", destination: QRectF) -> None:
        items: List[Tuple[dict, bool]] = []
        if self.patch_selection is not None:
            items.append(({"name": "Patch selection", "rect": self.patch_selection, "kind": "selection"}, False))
        if self.show_rectangles:
            items.extend(
                (rectangle, index == self.selected_rectangle)
                for index, rectangle in enumerate(self.rectangles)
            )
        if not items:
            return
        painter.setFont(QFont("Sans Serif", 9))
        colors = {
            "v3": QColor(255, 184, 77),
            "old": QColor(255, 128, 204),
            "selection": QColor(39, 205, 172),
        }
        for rectangle, selected in items:
            widget_rect = canvas.world_to_widget_rect(QRectF(*rectangle["rect"]))
            if not widget_rect.intersects(destination):
                continue
            pen = QPen(
                QColor(104, 220, 255) if selected else colors.get(rectangle["kind"], QColor(255, 184, 77)),
                3.0 if selected else 1.6,
            )
            if rectangle["kind"] in {"old", "selection"} and not selected:
                pen.setStyle(Qt.DashLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(widget_rect)
            if widget_rect.width() > 70 or selected:
                label = rectangle["name"]
                metrics = painter.fontMetrics()
                box = QRectF(
                    widget_rect.left(),
                    widget_rect.top() - metrics.height() - 4,
                    metrics.horizontalAdvance(label) + 10,
                    metrics.height() + 4,
                )
                if box.top() < destination.top():
                    box.moveTop(widget_rect.top() + 2)
                painter.fillRect(box, QColor(11, 20, 28, 200))
                painter.setPen(pen.color())
                painter.drawText(box, Qt.AlignCenter, label)

    def _paint_legend(self, painter: QPainter, destination: QRectF) -> None:
        legend = self.legend
        if not legend or self.hidden or self.data is None:
            return
        painter.save()
        painter.setFont(QFont("Sans Serif", 9))
        metrics = painter.fontMetrics()
        pad = 8.0
        row = metrics.height() + 3.0
        text_color = QColor(232, 240, 246)
        if legend["kind"] == "categories":
            chip = 10.0
            limit = max(120.0, min(destination.width() - 40.0, 380.0))
            lines: List[List[Tuple[tuple, float]]] = [[]]
            used = 0.0
            for item in legend["items"]:
                width = chip + 5 + metrics.horizontalAdvance(item[0]) + 12
                if lines[-1] and used + width > limit:
                    lines.append([])
                    used = 0.0
                lines[-1].append((item, width))
                used += width
            box_width = max(
                metrics.horizontalAdvance(legend["title"]),
                max(sum(width for _item, width in line) for line in lines),
            ) + 2 * pad
            box_height = 2 * pad + row * (1 + len(lines))
            box = QRectF(
                destination.left() + 10, destination.bottom() - 10 - box_height, box_width, box_height
            )
            painter.fillRect(box, QColor(11, 20, 28, 215))
            painter.setPen(text_color)
            painter.drawText(QPointF(box.left() + pad, box.top() + pad + metrics.ascent()), legend["title"])
            top = box.top() + pad + row
            for line in lines:
                left = box.left() + pad
                for (label, color, enabled), width in line:
                    painter.fillRect(
                        QRectF(left, top + (row - chip) / 2.0, chip, chip),
                        color if enabled else QColor(60, 70, 80),
                    )
                    painter.setPen(text_color if enabled else QColor(110, 120, 130))
                    painter.drawText(QPointF(left + chip + 5, top + metrics.ascent() + 1), label)
                    left += width
                top += row
        else:
            bar_width = 190.0
            box_width = max(bar_width, metrics.horizontalAdvance(legend["title"])) + 2 * pad
            box_height = 2 * pad + row + 12 + 4 + row
            box = QRectF(
                destination.left() + 10, destination.bottom() - 10 - box_height, box_width, box_height
            )
            painter.fillRect(box, QColor(11, 20, 28, 215))
            painter.setPen(text_color)
            painter.drawText(QPointF(box.left() + pad, box.top() + pad + metrics.ascent()), legend["title"])
            bar = QRectF(box.left() + pad, box.top() + pad + row, bar_width, 12)
            colors = legend["colors"]
            gradient = QLinearGradient(bar.left(), 0, bar.right(), 0)
            for step in range(0, 256, 15):
                gradient.setColorAt(step / 255.0, colors[step])
            gradient.setColorAt(1.0, colors[255])
            painter.fillRect(bar, QBrush(gradient))
            text_rect = QRectF(bar.left(), bar.bottom() + 3, bar_width, row)
            painter.drawText(text_rect, Qt.AlignLeft | Qt.AlignVCenter, legend["low"])
            painter.drawText(text_rect, Qt.AlignRight | Qt.AlignVCenter, legend["high"])
        painter.restore()


class StColorBar(QWidget):
    """The colour scale of the gene or QC colouring, with its range."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.colors: List[QColor] = []
        self.low = ""
        self.high = ""
        self.setMinimumHeight(36)

    def set_bar(self, colors: List[QColor], low: str, high: str) -> None:
        self.colors, self.low, self.high = colors, low, high
        self.update()

    def paintEvent(self, _event) -> None:
        if not self.colors:
            return
        painter = QPainter(self)
        bar = QRectF(1, 2, max(10, self.width() - 2), 13)
        gradient = QLinearGradient(bar.left(), 0, bar.right(), 0)
        for step in range(0, 256, 15):
            gradient.setColorAt(step / 255.0, self.colors[step])
        gradient.setColorAt(1.0, self.colors[255])
        painter.fillRect(bar, QBrush(gradient))
        painter.setPen(QColor(168, 187, 199))
        painter.setFont(QFont("Sans Serif", 9))
        text = QRectF(0, 18, self.width(), 16)
        painter.drawText(text, Qt.AlignLeft | Qt.AlignVCenter, self.low)
        painter.drawText(text, Qt.AlignRight | Qt.AlignVCenter, self.high)
        painter.end()


class SpatialPanel(QFrame):
    """Side panel of the Spatial transcriptomics tab, built when the tab is first opened."""

    def __init__(self, viewer: "LargeImageViewer") -> None:
        super().__init__()
        self.viewer = viewer
        self.setObjectName("sidePanel")
        self.setMinimumWidth(370)
        self.overlay = SpotOverlay()
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        # Results of background tasks are used only while their serials are current.
        self.image_serial = 0
        self.detect_serial = 0
        self.load_serial = 0
        self.manual_serial = 0
        self.active = False
        self.descriptor: Optional[ImageDescriptor] = None
        self.image_key: Optional[tuple] = None
        self.detecting = False
        self.detection_done = False
        self.matches: List[dict] = []
        self.other_samples: List[dict] = []
        self.match: Optional[dict] = None
        self.data: Optional[VisiumData] = None
        self.cache_dir: Optional[Path] = None
        self.cache_reason = ""
        self.loading = False
        self.load_error = ""
        self.process: Optional[QProcess] = None
        self.process_cache: Optional[Path] = None
        self.process_buffer = ""
        self.process_errors: collections.deque = collections.deque(maxlen=80)
        self.process_missing = ""
        self.process_cancelled = False
        self.process_started = 0.0
        self.process_message = ""
        self.kill_timer = QTimer(self)
        self.kill_timer.setSingleShot(True)
        self.kill_timer.setInterval(5000)
        self.kill_timer.timeout.connect(self._kill_process)
        self.current_gene: Optional[int] = None
        self.disabled_clusters: Dict[str, set] = {}
        self.color_tables: Dict[str, List[QColor]] = {}
        self.hover_spot: Optional[int] = None
        self.rectangles: List[dict] = []
        self.patch_folder: Optional[Path] = None
        self.rectangle_notes: List[str] = []
        self._build()
        self._show_state()

    # -- layout --------------------------------------------------------------

    def _section(self, layout: QVBoxLayout, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionLabel")
        layout.addWidget(label)
        return label

    def _card(self, layout: QVBoxLayout, title: str) -> QVBoxLayout:
        card = QFrame()
        card.setObjectName("cropCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 11, 12, 12)
        card_layout.setSpacing(7)
        self._section(card_layout, title)
        layout.addWidget(card)
        return card_layout

    def _build(self) -> None:
        self.setStyleSheet(
            """
            QLineEdit, QDoubleSpinBox {
                background-color: #233642; color: #f4f8fa; border: 1px solid #3c5667;
                border-radius: 6px; padding: 6px 8px;
            }
            QTreeWidget, QPlainTextEdit {
                background-color: #111d25; color: #dbe7ee; border: 1px solid #304653;
                border-radius: 7px;
            }
            QTreeWidget::item:selected { background-color: #20576d; }
            QHeaderView::section {
                background-color: #16232e; color: #88a3b5; border: none;
                padding: 3px 6px; font-size: 11px;
            }
            QSlider::groove:horizontal { height: 4px; background: #314755; border-radius: 2px; }
            QSlider::handle:horizontal {
                background: #45d9bd; width: 14px; margin: -6px 0; border-radius: 7px;
            }
            """
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(9)
        title = QLabel("Spatial transcriptomics")
        title.setFont(QFont("Sans Serif", 17, QFont.Bold))
        title.setStyleSheet("color: #68dcff;")
        layout.addWidget(title)
        subtitle = QLabel("10x Visium spots on this image • clusters, genes and QC from scanpy")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #91a8b7; padding-bottom: 4px;")
        layout.addWidget(subtitle)

        self._section(layout, "VISIUM SAMPLE")
        self.sample_combo = QComboBox()
        self.sample_combo.currentIndexChanged.connect(self._sample_chosen)
        layout.addWidget(self.sample_combo)
        sample_buttons = QHBoxLayout()
        load_button = QPushButton("Load Visium sample…")
        load_button.setToolTip(
            "Choose a Space Ranger output folder (with filtered_feature_bc_matrix.h5 "
            "and spatial/); it is only read"
        )
        load_button.clicked.connect(self._choose_sample_folder)
        self.search_button = QPushButton("Search again")
        self.search_button.setToolTip("Look again for Space Ranger folders near this image")
        self.search_button.clicked.connect(self._start_detection)
        sample_buttons.addWidget(load_button, 1)
        sample_buttons.addWidget(self.search_button)
        layout.addLayout(sample_buttons)
        self.sample_label = QLabel("")
        self.sample_label.setWordWrap(True)
        self.sample_label.setStyleSheet(
            "color: #b9cbd6; padding: 7px 9px; background: #111d25; border-radius: 6px;"
        )
        layout.addWidget(self.sample_label)

        self._section(layout, "ANALYSIS (SCANPY)")
        self.cache_label = QLabel("")
        self.cache_label.setWordWrap(True)
        self.cache_label.setStyleSheet("color: #8ea5b4; font-size: 11px;")
        layout.addWidget(self.cache_label)
        compute_row = QHBoxLayout()
        self.compute_button = QPushButton("Compute clusters")
        self.compute_button.setObjectName("primaryButton")
        self.compute_button.setToolTip(
            "Run gene_st_visium_prep.py with the scanpy environment: QC, normalisation, "
            "highly variable genes, PCA, Leiden clusters, UMAP and marker genes"
        )
        self.compute_button.clicked.connect(lambda: self._compute())
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel_compute)
        compute_row.addWidget(self.compute_button, 1)
        compute_row.addWidget(self.cancel_button)
        layout.addLayout(compute_row)
        self.compute_progress = QProgressBar()
        self.compute_progress.setRange(0, 1000)
        self.compute_progress.setTextVisible(False)
        layout.addWidget(self.compute_progress)

        display = self._card(layout, "DISPLAY")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        grid.setColumnStretch(1, 1)
        self.mode_combo = QComboBox()
        for key, label in ST_COLOR_MODES:
            self.mode_combo.addItem(label, key)
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        self.clustering_combo = QComboBox()
        self.clustering_combo.currentIndexChanged.connect(self._clustering_changed)
        self.gene_edit = QLineEdit()
        self.gene_edit.setPlaceholderText("Type a gene, e.g. OLFM4")
        self.gene_edit.returnPressed.connect(lambda: self._set_gene(self.gene_edit.text()))
        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(list(ST_COLORMAPS))
        self.cmap_combo.currentIndexChanged.connect(lambda _index: self._recolor())
        clip_row = QHBoxLayout()
        self.clip_low = QDoubleSpinBox()
        self.clip_high = QDoubleSpinBox()
        for box, value in ((self.clip_low, 0.0), (self.clip_high, 99.0)):
            box.setRange(0.0, 100.0)
            box.setDecimals(1)
            box.setSingleStep(1.0)
            box.setSuffix(" %")
            box.setValue(value)
            box.setKeyboardTracking(False)
            box.valueChanged.connect(lambda _value: self._recolor())
        clip_row.setContentsMargins(0, 0, 0, 0)
        clip_row.addWidget(self.clip_low)
        clip_row.addWidget(QLabel("to"))
        clip_row.addWidget(self.clip_high)
        self.clip_widget = QWidget()
        self.clip_widget.setLayout(clip_row)
        self.clip_low.setToolTip("Lower end of the colour scale: this percentile of the in-tissue spots")
        self.clip_high.setToolTip("Upper end of the colour scale: this percentile of the in-tissue spots")
        self.clustering_label = QLabel("Clustering")
        self.gene_label = QLabel("Gene")
        self.cmap_label = QLabel("Colormap")
        self.clip_label = QLabel("Clip")
        rows = (
            (QLabel("Colour by"), self.mode_combo),
            (self.clustering_label, self.clustering_combo),
            (self.gene_label, self.gene_edit),
            (self.cmap_label, self.cmap_combo),
        )
        for index, (label, widget) in enumerate(rows):
            grid.addWidget(label, index, 0)
            grid.addWidget(widget, index, 1)
        grid.addWidget(self.clip_label, len(rows), 0)
        grid.addWidget(self.clip_widget, len(rows), 1)
        display.addLayout(grid)

        self.legend_list = QListWidget()
        self.legend_list.setMaximumHeight(170)
        self.legend_list.setToolTip("Untick a cluster to hide its spots")
        self.legend_list.itemChanged.connect(self._legend_item_changed)
        display.addWidget(self.legend_list)
        legend_buttons = QHBoxLayout()
        self.all_clusters_button = QPushButton("All clusters")
        self.all_clusters_button.clicked.connect(lambda: self._set_all_clusters(True))
        self.no_clusters_button = QPushButton("None")
        self.no_clusters_button.clicked.connect(lambda: self._set_all_clusters(False))
        legend_buttons.addWidget(self.all_clusters_button, 1)
        legend_buttons.addWidget(self.no_clusters_button)
        self.legend_buttons = QWidget()
        self.legend_buttons.setLayout(legend_buttons)
        legend_buttons.setContentsMargins(0, 0, 0, 0)
        display.addWidget(self.legend_buttons)
        self.color_bar = StColorBar()
        display.addWidget(self.color_bar)
        self.range_label = QLabel("")
        self.range_label.setWordWrap(True)
        self.range_label.setStyleSheet("color: #8ea5b4; font-size: 11px;")
        display.addWidget(self.range_label)

        opacity_row = QHBoxLayout()
        opacity_row.addWidget(QLabel("Spot opacity"))
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(5, 100)
        self.opacity_slider.setValue(80)
        self.opacity_slider.valueChanged.connect(self._style_changed)
        self.opacity_value = QLabel("80 %")
        opacity_row.addWidget(self.opacity_slider, 1)
        opacity_row.addWidget(self.opacity_value)
        display.addLayout(opacity_row)
        self.outline_check = QCheckBox("Outline only (tissue stays visible)")
        self.outline_check.toggled.connect(self._style_changed)
        self.in_tissue_check = QCheckBox("In-tissue spots only")
        self.in_tissue_check.setChecked(True)
        self.in_tissue_check.setToolTip(
            "Untick to also show the spots Space Ranger found outside the tissue "
            "(grey rings: the filtered matrix has no data for them)"
        )
        self.in_tissue_check.toggled.connect(lambda _checked: self._recolor())
        self.hide_check = QCheckBox("Hide all spots (H)")
        self.hide_check.setShortcut("H")
        self.hide_check.toggled.connect(self._style_changed)
        display.addWidget(self.outline_check)
        display.addWidget(self.in_tissue_check)
        display.addWidget(self.hide_check)

        spot_card = self._card(layout, "SELECTED SPOT")
        self.spot_label = QLabel("Click a spot to see its details.")
        self.spot_label.setWordWrap(True)
        self.spot_label.setTextFormat(Qt.RichText)
        self.spot_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.spot_label.setStyleSheet("color: #cfe0ea;")
        spot_card.addWidget(self.spot_label)

        marker_card = self._card(layout, "MARKER GENES")
        marker_hint = QLabel("Top genes of each cluster (wilcoxon). Click a gene to colour the spots by it.")
        marker_hint.setWordWrap(True)
        marker_hint.setStyleSheet("color: #8ea5b4; font-size: 11px;")
        marker_card.addWidget(marker_hint)
        self.marker_tree = QTreeWidget()
        self.marker_tree.setColumnCount(3)
        self.marker_tree.setHeaderLabels(["Cluster / gene", "log2FC", "in cluster"])
        self.marker_tree.setColumnWidth(0, 150)
        self.marker_tree.setColumnWidth(1, 60)
        self.marker_tree.setMinimumHeight(230)
        self.marker_tree.itemClicked.connect(self._marker_clicked)
        marker_card.addWidget(self.marker_tree)

        rect_card = self._card(layout, "PATCH RECTANGLES")
        rect_buttons = QHBoxLayout()
        folder_button = QPushButton("Patch folder…")
        folder_button.setToolTip(
            "Show the exported patches of this image from a folder (read only): "
            "*_coordinates.json and the old selector's patch_coords.txt"
        )
        folder_button.clicked.connect(self._choose_patch_folder)
        self.rect_check = QCheckBox("Show")
        self.rect_check.setChecked(True)
        self.rect_check.toggled.connect(self._rectangles_toggled)
        rect_buttons.addWidget(folder_button, 1)
        rect_buttons.addWidget(self.rect_check)
        rect_card.addLayout(rect_buttons)
        self.rect_label = QLabel("No patch folder chosen.")
        self.rect_label.setWordWrap(True)
        self.rect_label.setStyleSheet("color: #8ea5b4; font-size: 11px;")
        rect_card.addWidget(self.rect_label)
        self.rect_list = QListWidget()
        self.rect_list.setMaximumHeight(150)
        self.rect_list.currentRowChanged.connect(self._rectangle_chosen)
        self.rect_list.itemDoubleClicked.connect(self._zoom_to_rectangle)
        self.rect_list.setToolTip("Select a rectangle to list its spots; double-click to go there")
        rect_card.addWidget(self.rect_list)
        self.rect_spots_label = QLabel("")
        self.rect_spots_label.setWordWrap(True)
        self.rect_spots_label.setStyleSheet("color: #cfe0ea;")
        rect_card.addWidget(self.rect_spots_label)
        self.rect_spots_text = QPlainTextEdit()
        self.rect_spots_text.setReadOnly(True)
        self.rect_spots_text.setMaximumHeight(150)
        self.rect_spots_text.setPlaceholderText("Spots whose centre lies inside the selected rectangle")
        rect_card.addWidget(self.rect_spots_text)

        self.cursor_label = QLabel("Cursor —")
        self.cursor_label.setWordWrap(True)
        self.cursor_label.setStyleSheet("color: #7f98a8;")
        layout.addWidget(self.cursor_label)
        layout.addStretch(1)
        self._mode_changed()

    # -- state ---------------------------------------------------------------

    def _status(self, message: str) -> None:
        self.viewer.statusBar().showMessage(message)

    def _canvas(self) -> "LargeImageCanvas":
        return self.viewer.canvas

    @staticmethod
    def _image_key(descriptor: Optional[ImageDescriptor]) -> Optional[tuple]:
        if descriptor is None:
            return None
        return (str(descriptor.path), descriptor.file_size, descriptor.width, descriptor.height)

    def activate(self) -> None:
        self.active = True
        self.overlay.patch_selection = self._canvas().selected_pixel_region()
        self._refresh_rectangle_list()
        descriptor = self.viewer.descriptor
        if self._image_key(descriptor) != self.image_key:
            self.image_changed(descriptor)
        elif descriptor is not None and not self.detection_done and not self.detecting:
            self._start_detection()
        self._recolor()
        self._show_state()

    def deactivate(self) -> None:
        self.active = False
        self.cursor_label.setText("Cursor —")

    def image_changed(self, descriptor: Optional[ImageDescriptor]) -> None:
        """A new image is open: forget the old sample and, when shown, look for one."""

        key = self._image_key(descriptor)
        self.descriptor = descriptor
        if key == self.image_key:
            return
        self.image_serial += 1
        self.image_key = key
        self.detecting = False
        self.detection_done = False
        self.loading = False
        self.load_error = ""
        self.matches = []
        self.other_samples = []
        self.match = None
        self.data = None
        self.cache_dir = None
        self.cache_reason = ""
        self.current_gene = None
        self.overlay.data = None
        self.overlay.selected = None
        self.overlay.legend = None
        self.overlay.palette = []
        self.overlay.palette_index = np.empty(0, dtype=np.int32)
        self.rectangles = []
        self.patch_folder = None
        self.rectangle_notes = []
        self.overlay.rectangles = []
        self.overlay.selected_rectangle = None
        self.sample_combo.blockSignals(True)
        self.sample_combo.clear()
        self.sample_combo.blockSignals(False)
        self.spot_label.setText("Click a spot to see its details.")
        self._fill_data_controls()
        self._refresh_rectangle_list()
        if self.active and descriptor is not None:
            self._start_detection()
        self._show_state()
        self._canvas().update()

    def _show_state(self) -> None:
        descriptor = self.descriptor
        running = self.process is not None
        if descriptor is None:
            text = "Open an image first."
        elif self.detecting:
            text = f"Looking for a Visium sample near {descriptor.path.name}…"
        elif self.match is not None:
            text = self.match["message"]
            if self.match.get("warning"):
                text += "\n⚠ " + self.match["warning"]
        elif self.detection_done and not self.matches:
            text = (
                f"No Visium sample near {descriptor.path.name} matches it"
                + (
                    f" ({len(self.other_samples)} other sample(s) belong to other images)"
                    if self.other_samples
                    else ""
                )
                + ". Use “Load Visium sample…” to choose a Space Ranger folder."
            )
        elif self.matches:
            text = "Choose a sample above; none is the very same image file."
        else:
            text = "Spots appear here once a Visium sample is found or loaded."
        self.sample_label.setText(text)
        self.search_button.setEnabled(descriptor is not None and not self.detecting)

        if self.match is None:
            cache_text = ""
        elif running:
            cache_text = self.process_message or "Computing…"
        elif self.loading:
            cache_text = f"Loading the analysis cache…\n{self.cache_dir}"
        elif self.data is not None and self.data.has_expression:
            meta = self.data.meta
            parameters = meta.get("parameters") or {}
            hvg = parameters.get("hvg") or {}
            counts = meta.get("counts") or {}
            clusterings = ", ".join(
                f"{info.get('label', key)}: {info.get('n_clusters', '?')}"
                for key, info in (meta.get("clusterings") or {}).items()
            )
            cache_text = (
                f"{counts.get('spots_in_matrix', '?'):,} spots × {counts.get('genes', '?'):,} genes; "
                f"clusters {clusterings}. HVG flavor {hvg.get('flavor', '?')}, scanpy "
                f"{(meta.get('versions') or {}).get('scanpy', '?')}, made "
                f"{str(meta.get('created_utc', ''))[:16].replace('T', ' ')} UTC in "
                f"{meta.get('seconds', '?')} s.\n{self.cache_dir}"
            )
            if hvg.get("flavor") and hvg.get("flavor") != "seurat_v3":
                cache_text += f"\nNote: computed with flavor '{hvg.get('flavor')}', not seurat_v3."
        else:
            reason = self.load_error or self.cache_reason or "no analysis cache yet"
            cache_text = (
                f"Spot positions only: {reason}. Compute the clusters, normalised "
                f"expression and markers once (about half a minute); the cache goes to\n"
                f"{self.cache_dir}"
            )
        self.cache_label.setText(cache_text)
        has_cache = self.data is not None and self.data.has_expression
        self.compute_button.setVisible(self.match is not None and not running)
        self.compute_button.setEnabled(self.match is not None and not running and not self.loading)
        self.compute_button.setText("Recompute…" if has_cache else "Compute clusters")
        self.compute_button.setObjectName("" if has_cache else "primaryButton")
        self.compute_button.style().unpolish(self.compute_button)
        self.compute_button.style().polish(self.compute_button)
        self.cancel_button.setVisible(running)
        self.compute_progress.setVisible(running)
        self.mode_combo.setEnabled(has_cache)

    # -- finding and loading a sample ----------------------------------------

    def _start_detection(self) -> None:
        descriptor = self.descriptor
        if descriptor is None or self.detecting:
            return
        self.detecting = True
        self.detect_serial += 1
        worker = StTaskWorker(
            (self.image_serial, self.detect_serial), detect_visium_samples, descriptor
        )
        worker.signals.finished.connect(self._detection_finished)
        self.pool.start(worker)
        self._show_state()

    def _detection_finished(self, payload: dict) -> None:
        if payload.get("token") != (self.image_serial, self.detect_serial):
            return
        self.detecting = False
        self.detection_done = True
        if "error" in payload:
            self.sample_label.setText(f"Could not search for Visium samples: {payload['error']}")
            return
        results = payload["result"]
        candidates = ("identical", "consistent")
        self.matches = [item for item in results if item["ok"] and item["status"] in candidates]
        self.other_samples = [item for item in self.matches_excluded(results, candidates)]
        self.sample_combo.blockSignals(True)
        self.sample_combo.clear()
        self.sample_combo.addItem("No Visium sample", None)
        for index, item in enumerate(self.matches):
            self.sample_combo.addItem(f"{item['name']}{self._match_suffix(item)}", index)
        self.sample_combo.blockSignals(False)
        if self.matches and self.matches[0]["status"] == "identical":
            self.sample_combo.setCurrentIndex(1)
        else:
            self._show_state()
        if self.descriptor is not None:
            found = (
                f"Visium sample {self.matches[0]['name']} matches {self.descriptor.path.name}"
                if self.matches
                else f"No Visium sample found for {self.descriptor.path.name}"
            )
            self._status(found)

    @staticmethod
    def _match_suffix(match: dict) -> str:
        return {
            "identical": "",
            "consistent": "  (not verified)",
            "same_dimensions": "  (another image file)",
        }.get(match["status"], "")

    @staticmethod
    def matches_excluded(results: List[dict], candidates: Tuple[str, ...]) -> List[dict]:
        return [item for item in results if not (item["ok"] and item["status"] in candidates)]

    def _sample_chosen(self, index: int) -> None:
        data = self.sample_combo.itemData(index)
        if data is None:
            self._use_match(None)
        else:
            self._use_match(self.matches[int(data)])

    def _choose_sample_folder(self) -> None:
        if self.descriptor is None:
            QMessageBox.information(self, "No image", "Open an image first.")
            return
        start = str(self.descriptor.path.parent)
        folder = QFileDialog.getExistingDirectory(
            self, "Space Ranger output folder of this image (only read)", start
        )
        if folder:
            self.load_sample_folder(Path(folder))

    def load_sample_folder(self, folder: Path) -> None:
        """Check a hand-picked Space Ranger folder against the image, then use it."""

        descriptor = self.descriptor
        if descriptor is None:
            return
        self.manual_serial += 1
        worker = StTaskWorker(
            (self.image_serial, self.manual_serial),
            lambda: match_visium_sample(descriptor, visium_sample_layout(folder)),
        )
        worker.signals.finished.connect(self._manual_match_finished)
        self.pool.start(worker)
        self._status(f"Checking {folder.name} against {self.descriptor.path.name}…")

    def _manual_match_finished(self, payload: dict) -> None:
        if payload.get("token") != (self.image_serial, self.manual_serial):
            return
        if "error" in payload:
            QMessageBox.warning(self, "Not a Visium sample", payload["error"])
            return
        match = payload["result"]
        if not match["ok"]:
            QMessageBox.warning(
                self,
                "Visium sample does not match this image",
                match["message"] + "\n\nIts spots are not drawn, because their pixel "
                "coordinates belong to another image.",
            )
            self._status(f"{match['name']} does not match this image; not drawn")
            return
        if match["status"] == "same_dimensions":
            answer = QMessageBox.warning(
                self,
                "Not the same image file",
                match["message"] + "\n\n" + match["warning"] + "\n\nDraw its spots anyway?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                self._status(f"{match['name']} not drawn")
                return
        elif match.get("warning"):
            QMessageBox.warning(self, "Check the alignment", match["warning"])
        sample_dir = str(match["layout"]["sample_dir"]).lower()
        for index, item in enumerate(self.matches):
            if str(item["layout"]["sample_dir"]).lower() == sample_dir:
                self.matches[index] = match
                break
        else:
            self.matches.append(match)
            index = len(self.matches) - 1
        self.detection_done = True
        if self.sample_combo.count() == 0:
            self.sample_combo.addItem("No Visium sample", None)
        combo_index = self.sample_combo.findData(index)
        if combo_index < 0:
            self.sample_combo.addItem(f"{match['name']}{self._match_suffix(match)}", index)
            combo_index = self.sample_combo.count() - 1
        if self.sample_combo.currentIndex() == combo_index:
            self._use_match(match)
        else:
            self.sample_combo.setCurrentIndex(combo_index)

    def _use_match(self, match: Optional[dict]) -> None:
        self.load_serial += 1
        self.match = match
        self.loading = False
        self.load_error = ""
        self.overlay.selected = None
        self.spot_label.setText("Click a spot to see its details.")
        if match is None:
            self.data = None
            self.cache_dir = None
            self.overlay.data = None
        else:
            self.data = VisiumData.from_positions(match)
            self.overlay.data = self.data
            self.cache_dir = st_cache_dir() / visium_cache_key(Path(match["layout"]["sample_dir"]))
            meta, self.cache_reason = visium_cache_status(self.cache_dir)
            if meta is not None:
                self._start_loading(meta)
        self._fill_data_controls()
        self._recolor()
        self._update_rectangle_spots()
        self._show_state()

    def _start_loading(self, meta: dict) -> None:
        assert self.cache_dir is not None
        self.loading = True
        worker = StTaskWorker(
            (self.image_serial, self.load_serial), VisiumData.load_cache, self.cache_dir, meta
        )
        worker.signals.finished.connect(self._loading_finished)
        self.pool.start(worker)

    def _loading_finished(self, payload: dict) -> None:
        if payload.get("token") != (self.image_serial, self.load_serial):
            return
        self.loading = False
        if "error" in payload:
            self.load_error = f"the analysis cache could not be loaded ({payload['error']})"
            self._status("The Visium analysis cache could not be loaded")
        else:
            data = payload["result"]
            barcodes = self.match["positions"]["barcode"] if self.match is not None else None
            if barcodes is not None and len(data.barcodes) == len(barcodes) and all(
                a == b for a, b in zip(data.barcodes.tolist(), barcodes.tolist())
            ):
                self.data = data
                self.overlay.data = data
                self.overlay.selected = None
                self._status(f"Visium sample {data.name} ready: {len(data.genes):,} genes")
            else:
                self.load_error = "the cache's spots differ from the sample's positions file"
        self._fill_data_controls()
        self._recolor()
        self._update_rectangle_spots()
        self._show_state()

    # -- computing the cache -----------------------------------------------------

    def _compute(self, flavor: Optional[str] = None) -> None:
        if self.match is None or self.cache_dir is None or self.process is not None:
            return
        python = scanpy_python()
        if not python.exists():
            QMessageBox.warning(
                self,
                "scanpy environment not found",
                f"{python} does not exist. Start the viewer with --scanpy-python pointing "
                "to the Python of an environment with scanpy, anndata, igraph and leidenalg.",
            )
            return
        if not VISIUM_PREP_SCRIPT.is_file():
            QMessageBox.warning(
                self, "Helper script missing", f"{VISIUM_PREP_SCRIPT} is missing."
            )
            return
        sample_dir = Path(self.match["layout"]["sample_dir"])
        protected = sample_dir.parent if sample_dir.name.lower() == "outs" else sample_dir
        guards = [protected.parent.parent]
        if self.descriptor is not None:
            guards.append(self.descriptor.path.parent)
        for folder in guards:
            if path_is_inside(self.cache_dir, folder):
                QMessageBox.warning(
                    self,
                    "Cache folder inside the data",
                    f"The analysis cache {self.cache_dir} would be written inside {folder}. "
                    "Start the viewer with --st-cache-dir outside the data folders.",
                )
                return
        if self.data is not None and self.data.has_expression:
            answer = QMessageBox.question(
                self,
                "Recompute the analysis?",
                f"The cache of {self.match['name']} is up to date. Compute it again "
                "with the default parameters and replace it?",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer != QMessageBox.Yes:
                return
        arguments = [
            "-I",
            "-u",
            str(VISIUM_PREP_SCRIPT),
            "--sample-dir",
            str(sample_dir),
            "--out-dir",
            str(self.cache_dir),
        ]
        if flavor:
            arguments += ["--hvg-flavor", flavor]
        process = QProcess(self)
        process.setProgram(str(python))
        process.setArguments(arguments)
        process.readyReadStandardOutput.connect(self._process_stdout)
        process.readyReadStandardError.connect(self._process_stderr)
        process.finished[int, QProcess.ExitStatus].connect(self._process_finished)
        process.errorOccurred.connect(self._process_error)
        self.process = process
        self.process_cache = self.cache_dir
        self.process_buffer = ""
        self.process_errors.clear()
        self.process_missing = ""
        self.process_cancelled = False
        self.process_started = time.monotonic()
        self.process_message = "Starting scanpy…"
        self.compute_progress.setValue(0)
        process.start()
        self._show_state()
        self._status(f"Computing the Visium analysis of {self.match['name']} in the background…")

    def _process_stdout(self) -> None:
        if self.process is None:
            return
        self.process_buffer += bytes(self.process.readAllStandardOutput()).decode("utf-8", "replace")
        *lines, self.process_buffer = self.process_buffer.split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("PROGRESS "):
                parts = line.split(" ", 2)
                try:
                    self.compute_progress.setValue(int(float(parts[1]) * 1000))
                except (IndexError, ValueError):
                    continue
                elapsed = time.monotonic() - self.process_started
                self.process_message = f"{parts[2] if len(parts) > 2 else ''} ({elapsed:.0f} s)"
                self.cache_label.setText(self.process_message)

    def _process_stderr(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardError()).decode("utf-8", "replace")
        for line in text.splitlines():
            if line.strip():
                self.process_errors.append(line.rstrip())
            if line.startswith("MISSING:"):
                self.process_missing = line[len("MISSING:"):].strip()

    def _process_error(self, error) -> None:
        if error == QProcess.FailedToStart and self.process is not None:
            self.process_errors.append(f"Could not start {scanpy_python()}")

    def _kill_process(self) -> None:
        if self.process is not None and self.process.state() != QProcess.NotRunning:
            self.process.kill()

    def _cancel_compute(self) -> None:
        if self.process is None:
            return
        self.process_cancelled = True
        self.process_message = "Cancelling…"
        self.cache_label.setText(self.process_message)
        self.process.terminate()
        self.kill_timer.start()

    @staticmethod
    def _remove_partial(cache: Optional[Path]) -> None:
        """Remove what an interrupted run left in the cache root (only its own temp folders)."""

        if cache is None or not cache.parent.is_dir():
            return
        for pattern in (f".{cache.name}.partial-*", f".{cache.name}.old-*"):
            for leftover in cache.parent.glob(pattern):
                shutil.rmtree(leftover, ignore_errors=True)

    def _process_finished(self, exit_code: int, exit_status) -> None:
        process = self.process
        if process is None:
            return
        self._process_stdout()
        self._process_stderr()
        cache = self.process_cache
        cancelled = self.process_cancelled
        self.process = None
        self.kill_timer.stop()
        process.deleteLater()
        if cancelled or exit_status != QProcess.NormalExit or exit_code not in (0,):
            self._remove_partial(cache)
        self._show_state()
        if cancelled:
            self._status("Visium analysis cancelled; nothing was written")
            return
        if exit_status == QProcess.NormalExit and exit_code == 0:
            elapsed = time.monotonic() - self.process_started
            self._status(f"Visium analysis finished in {elapsed:.0f} s")
            if cache is not None and cache == self.cache_dir:
                meta, self.cache_reason = visium_cache_status(cache)
                if meta is not None:
                    self._start_loading(meta)
                self._show_state()
            return
        if exit_code == VISIUM_PREP_MISSING_EXIT and self.process_missing:
            if self._ask_flavor_fallback(self.process_missing):
                self._compute(flavor="seurat")
            else:
                self._status("Visium analysis not computed: a package is missing")
            return
        details = "\n".join(list(self.process_errors)[-14:]) or "(no error output)"
        self._status("The Visium analysis failed")
        QMessageBox.critical(
            self,
            "Visium analysis failed",
            f"gene_st_visium_prep.py stopped (exit code {exit_code}).\n\n{details}",
        )

    def _ask_flavor_fallback(self, message: str) -> bool:
        """Ask before computing with another highly-variable-gene flavor."""

        answer = QMessageBox.question(
            self,
            "A scanpy package is missing",
            f"{message}\n\nCompute now with flavor 'seurat' instead? It is recorded in "
            "the cache, and “Recompute…” can redo it with seurat_v3 later.",
            QMessageBox.Yes | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        return answer == QMessageBox.Yes

    def shutdown(self) -> None:
        """The viewer closes: stop a running computation and remove its leftovers."""

        process = self.process
        if process is None:
            return
        self.process_cancelled = True
        process.kill()
        process.waitForFinished(3000)
        self.process = None
        self._remove_partial(self.process_cache)

    # -- colouring -------------------------------------------------------------

    def _fill_data_controls(self) -> None:
        data = self.data
        self.clustering_combo.blockSignals(True)
        self.clustering_combo.clear()
        if data is not None and data.has_expression:
            for key, info in data.clusterings.items():
                self.clustering_combo.addItem(info["label"], key)
            preferred = self.clustering_combo.findData("leiden_0.5")
            self.clustering_combo.setCurrentIndex(max(0, preferred))
            completer = QCompleter(sorted(data.genes, key=str.lower), self.gene_edit)
            completer.setCaseSensitivity(Qt.CaseInsensitive)
            completer.setFilterMode(Qt.MatchStartsWith)
            completer.setMaxVisibleItems(14)
            completer.activated[str].connect(self._set_gene)
            self.gene_edit.setCompleter(completer)
        else:
            self.gene_edit.setCompleter(None)
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(0)
            self.mode_combo.blockSignals(False)
        self.clustering_combo.blockSignals(False)
        self._fill_legend_list()
        self._fill_marker_tree()
        self._mode_changed(recolor=False)

    def _current_clustering(self) -> Optional[str]:
        key = self.clustering_combo.currentData()
        if self.data is None or key not in self.data.clusterings:
            return None
        return key

    def _fill_legend_list(self) -> None:
        self.legend_list.blockSignals(True)
        self.legend_list.clear()
        key = self._current_clustering()
        if key is not None:
            info = self.data.clusterings[key]
            disabled = self.disabled_clusters.setdefault(key, set())
            for category in info["categories"]:
                item = QListWidgetItem(
                    color_icon(QColor(info["colors"].get(category, "#888888"))),
                    f"{category}   ({info['sizes'].get(category, 0):,} spots)",
                )
                item.setData(Qt.UserRole, category)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked if category in disabled else Qt.Checked)
                self.legend_list.addItem(item)
        self.legend_list.blockSignals(False)

    def _fill_marker_tree(self) -> None:
        self.marker_tree.clear()
        key = self._current_clustering()
        if key is None:
            return
        info = self.data.clusterings[key]
        for category in info["categories"]:
            top = QTreeWidgetItem(
                [f"Cluster {category}", "", f"{info['sizes'].get(category, 0):,} spots"]
            )
            top.setIcon(0, color_icon(QColor(info["colors"].get(category, "#888888"))))
            for row in info["markers"].get(category, []):
                try:
                    fold = f"{float(row['logfoldchange']):.2f}"
                    share = f"{float(row['pct_in_cluster']) * 100:.0f} %"
                    tip = (
                        f"{row['gene']}: score {float(row['score']):.1f}, adjusted p "
                        f"{float(row['pval_adj']):.2g}; in {float(row['pct_in_cluster']):.0%} "
                        f"of this cluster's spots and {float(row['pct_rest']):.0%} of the others"
                    )
                except (KeyError, TypeError, ValueError):
                    fold, share, tip = "", "", row.get("gene", "")
                child = QTreeWidgetItem([row["gene"], fold, share])
                child.setData(0, Qt.UserRole, row["gene"])
                child.setToolTip(0, tip)
                top.addChild(child)
            self.marker_tree.addTopLevelItem(top)

    def _mode_changed(self, _index: int = 0, recolor: bool = True) -> None:
        mode = self.mode_combo.currentData()
        analysed = self.data is not None and self.data.has_expression
        clusters = mode == "clusters" and analysed
        continuous = mode != "clusters" and analysed
        for widget in (self.clustering_label, self.clustering_combo, self.legend_list, self.legend_buttons):
            widget.setVisible(clusters)
        for widget in (self.gene_label, self.gene_edit):
            widget.setVisible(mode == "gene" and analysed)
        for widget in (self.cmap_label, self.cmap_combo, self.clip_label, self.clip_widget, self.color_bar):
            widget.setVisible(continuous)
        if recolor:
            self._recolor()

    def _clustering_changed(self, _index: int) -> None:
        self._fill_legend_list()
        self._fill_marker_tree()
        self._recolor()
        if self.overlay.selected is not None:
            self._show_spot(self.overlay.selected)

    def _legend_item_changed(self, item: QListWidgetItem) -> None:
        key = self._current_clustering()
        if key is None:
            return
        disabled = self.disabled_clusters.setdefault(key, set())
        category = item.data(Qt.UserRole)
        if item.checkState() == Qt.Checked:
            disabled.discard(category)
        else:
            disabled.add(category)
        self._recolor()

    def _set_all_clusters(self, enabled: bool) -> None:
        key = self._current_clustering()
        if key is None:
            return
        self.disabled_clusters[key] = set() if enabled else set(self.data.clusterings[key]["categories"])
        self._fill_legend_list()
        self._recolor()

    def _set_gene(self, name: str) -> None:
        name = (name or "").strip()
        if not name or self.data is None or not self.data.has_expression:
            return
        index = self.data.gene_lookup.get(name.lower())
        if index is None:
            self._status(f"Gene {name} is not in this sample's matrix")
            self.range_label.setText(f"Gene “{name}” not found.")
            return
        self.current_gene = index
        self.gene_edit.setText(self.data.genes[index])
        gene_mode = self.mode_combo.findData("gene")
        if self.mode_combo.currentIndex() != gene_mode:
            self.mode_combo.setCurrentIndex(gene_mode)
        else:
            self._recolor()
        if self.overlay.selected is not None:
            self._show_spot(self.overlay.selected)

    def _marker_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        gene = item.data(0, Qt.UserRole)
        if gene:
            self._set_gene(str(gene))

    def _style_changed(self, *_args) -> None:
        self.opacity_value.setText(f"{self.opacity_slider.value()} %")
        self.overlay.opacity = self.opacity_slider.value() / 100.0
        self.overlay.outline_only = self.outline_check.isChecked()
        self.overlay.hidden = self.hide_check.isChecked()
        self._canvas().update()

    def _color_table(self, name: str) -> List[QColor]:
        if name not in self.color_tables:
            self.color_tables[name] = colormap_colors(name)
        return self.color_tables[name]

    def _recolor(self) -> None:
        overlay = self.overlay
        data = self.data
        self._style_changed()
        if data is None:
            overlay.palette = []
            overlay.palette_index = np.empty(0, dtype=np.int32)
            overlay.legend = None
            self.color_bar.set_bar([], "", "")
            self.range_label.setText("")
            self._canvas().update()
            return
        count = len(data.x)
        if not data.has_expression:
            palette = [ST_POSITIONS_COLOR]
            index = np.where(data.in_tissue, 0, -2).astype(np.int32)
            legend = {
                "kind": "categories",
                "title": f"{data.name}: spot positions (no analysis yet)",
                "items": [("in tissue", ST_POSITIONS_COLOR, True), ("outside tissue", ST_NO_DATA_COLOR, not self.in_tissue_check.isChecked())],
            }
            self.range_label.setText("")
        else:
            mode = self.mode_combo.currentData()
            if mode == "clusters":
                key = self._current_clustering()
                info = data.clusterings[key] if key else {"categories": [], "colors": {}, "values": np.full(count, "", dtype=object), "label": ""}
                categories = info["categories"]
                palette = [QColor(info["colors"].get(category, "#888888")) for category in categories]
                lookup = {category: position for position, category in enumerate(categories)}
                index = np.array([lookup.get(value, -2) for value in info["values"]], dtype=np.int32)
                disabled = self.disabled_clusters.get(key, set())
                for category in disabled:
                    index[index == lookup.get(category, -9)] = -1
                legend = {
                    "kind": "categories",
                    "title": f"{data.name} · {info['label']}",
                    "items": [
                        (category, palette[position], category not in disabled)
                        for position, category in enumerate(categories)
                    ],
                }
                self.color_bar.set_bar([], "", "")
                self.range_label.setText("")
            else:
                palette = self._color_table(self.cmap_combo.currentText())
                if mode == "gene":
                    if self.current_gene is None:
                        values = np.full(count, np.nan)
                        title = "Choose a gene"
                    else:
                        values = data.gene_values(self.current_gene)
                        title = f"{data.genes[self.current_gene]} · log1p(counts per 10k)"
                else:
                    values = data.qc[mode]
                    title = f"QC · {ST_QC_LABELS[mode]}"
                reference = values[data.in_tissue & np.isfinite(values)]
                low_percent = min(self.clip_low.value(), self.clip_high.value())
                high_percent = max(self.clip_low.value(), self.clip_high.value())
                if len(reference):
                    low = float(np.percentile(reference, low_percent))
                    high = float(np.percentile(reference, high_percent))
                    if high <= low:
                        high = float(reference.max())
                else:
                    low, high = 0.0, 1.0
                span = high - low if high > low else 1.0
                scaled = np.clip((values - low) / span, 0.0, 1.0)
                index = np.where(
                    np.isfinite(values), np.round(np.nan_to_num(scaled) * 255.0), -2
                ).astype(np.int32)
                number = "{:.1f}" if mode == "pct_counts_mt" else ("{:.2f}" if mode == "gene" else "{:,.0f}")
                low_text, high_text = number.format(low), number.format(high)
                legend = {"kind": "continuous", "title": title, "colors": palette, "low": low_text, "high": high_text}
                self.color_bar.set_bar(palette, low_text, high_text)
                detail = ""
                if mode == "gene" and self.current_gene is not None:
                    expressing = int(np.count_nonzero(reference > 0))
                    detail = (
                        f"{data.genes[self.current_gene]} is detected in {expressing:,} of "
                        f"{len(reference):,} in-tissue spots. "
                    )
                self.range_label.setText(
                    f"{detail}Colour scale {low_text} – {high_text}: p{low_percent:g}–p{high_percent:g} "
                    "of the in-tissue spots; values outside are clipped."
                )
        if self.in_tissue_check.isChecked():
            index[~data.in_tissue] = -1
        overlay.palette = palette
        overlay.palette_index = index
        overlay.legend = legend
        self._canvas().update()

    # -- spots ---------------------------------------------------------------------

    def spot_clicked(self, point: Tuple[float, float]) -> None:
        if not self.active or self.data is None:
            return
        tolerance = 6.0 / max(1e-9, self._canvas().view_scale)
        spot = self.overlay.spot_at(point[0], point[1], tolerance)
        self.overlay.selected = spot
        self._show_spot(spot)
        self._canvas().update()

    def clear_spot_selection(self) -> None:
        self.overlay.selected = None
        self._show_spot(None)
        self._canvas().update()

    def _show_spot(self, spot: Optional[int]) -> None:
        data = self.data
        if data is None or spot is None:
            self.spot_label.setText("Click a spot to see its details.")
            return
        escape = html.escape
        lines = [
            f"<b>{escape(str(data.barcodes[spot]))}</b>",
            f"Array row {int(data.array_row[spot])}, column {int(data.array_col[spot])} · "
            + ("in tissue" if data.in_tissue[spot] else "outside the tissue"),
            f"Centre x {data.x[spot]:,.0f}, y {data.y[spot]:,.0f} px (full resolution)",
        ]
        if not data.has_expression:
            lines.append("<i>Compute the analysis for clusters and expression.</i>")
        elif not data.in_matrix[spot]:
            lines.append("<i>Not in the filtered matrix: no expression data.</i>")
        else:
            current = self._current_clustering()
            clusters = []
            for key, info in data.clusterings.items():
                text = f"{escape(info['label'])}: <b>{escape(str(info['values'][spot]) or '–')}</b>"
                clusters.append(f"<u>{text}</u>" if key == current else text)
            lines.append("Cluster " + " · ".join(clusters))
            total = data.qc["total_counts"][spot]
            genes = data.qc["n_genes_by_counts"][spot]
            mito = data.qc["pct_counts_mt"][spot]
            lines.append(
                f"Total counts {total:,.0f} · genes {genes:,.0f} · mitochondrial {mito:.1f} %"
            )
            if self.current_gene is not None:
                value = float(data.gene_values(self.current_gene)[spot])
                approx = data.approximate_counts(spot, value)
                lines.append(
                    f"{escape(data.genes[self.current_gene])}: <b>{value:.3f}</b> log1p(CP10k)"
                    + (f" ≈ {approx:,} counts" if approx is not None else "")
                )
            top = data.spot_top_genes(spot, 8)
            if top:
                items = []
                for gene, value in top:
                    approx = data.approximate_counts(spot, value)
                    items.append(f"{escape(gene)} {approx:,}" if approx is not None else escape(gene))
                lines.append("Top genes (counts): " + ", ".join(items))
        self.spot_label.setText("<br>".join(lines))

    def cursor_moved(self, position: Tuple[float, float]) -> None:
        x, y = position
        text = f"Cursor  x {int(x):,}  y {int(y):,}"
        if self.data is not None and len(self.overlay.palette_index) == len(self.data.x):
            tolerance = 4.0 / max(1e-9, self._canvas().view_scale)
            spot = self.overlay.spot_at(x, y, tolerance)
            if spot is not None:
                text += f"  •  {self.data.barcodes[spot]}"
                key = self._current_clustering()
                if key is not None and self.data.in_matrix[spot]:
                    text += f", cluster {self.data.clusterings[key]['values'][spot]}"
        self.cursor_label.setText(text)

    # -- patch rectangles ------------------------------------------------------------

    def _choose_patch_folder(self) -> None:
        if self.descriptor is None:
            QMessageBox.information(self, "No image", "Open an image first.")
            return
        start = str(self.patch_folder or self.descriptor.path.parent)
        folder = QFileDialog.getExistingDirectory(
            self, "Folder of exported patches of this image (only read)", start
        )
        if folder:
            self.load_patch_folder(Path(folder))

    def load_patch_folder(self, folder: Path) -> None:
        if self.descriptor is None:
            return
        try:
            rectangles, notes = read_patch_rectangles(folder, self.descriptor)
        except OSError as exc:
            QMessageBox.warning(self, "Cannot read the folder", str(exc))
            return
        self.patch_folder = folder
        self.rectangles = rectangles
        self.rectangle_notes = notes
        self.overlay.rectangles = rectangles
        self.overlay.selected_rectangle = None
        self._refresh_rectangle_list()
        self._canvas().update()

    def _refresh_rectangle_list(self) -> None:
        self.rect_list.blockSignals(True)
        self.rect_list.clear()
        selection = self.overlay.patch_selection
        if selection is not None:
            item = QListWidgetItem("Patch selection (Patches tab)")
            item.setData(Qt.UserRole, -1)
            self.rect_list.addItem(item)
        for index, rectangle in enumerate(self.rectangles):
            x, y, width, height = rectangle["rect"]
            item = QListWidgetItem(rectangle["name"])
            item.setData(Qt.UserRole, index)
            item.setToolTip(
                f"{rectangle['source']}\nx {x:,}, y {y:,}, {width:,} × {height:,} px (level 0)"
            )
            self.rect_list.addItem(item)
        self.rect_list.blockSignals(False)
        if self.patch_folder is None:
            text = "No patch folder chosen."
        else:
            kinds = collections.Counter(rectangle["kind"] for rectangle in self.rectangles)
            text = (
                f"{self.patch_folder.name}: {len(self.rectangles)} patch(es) of this image"
                + (f" ({kinds['v3']} from coordinates JSONs, {kinds['old']} from patch_coords.txt)" if self.rectangles else "")
                + "."
            )
            if self.rectangle_notes:
                text += " " + "; ".join(self.rectangle_notes) + "."
        self.rect_label.setText(text)
        self.rect_spots_label.setText("")
        self.rect_spots_text.clear()

    def _rectangles_toggled(self, checked: bool) -> None:
        self.overlay.show_rectangles = checked
        self._canvas().update()

    def _selected_rectangle(self) -> Optional[Tuple[str, Tuple[int, int, int, int]]]:
        item = self.rect_list.currentItem()
        if item is None:
            return None
        index = int(item.data(Qt.UserRole))
        if index < 0:
            if self.overlay.patch_selection is None:
                return None
            return "Patch selection", tuple(self.overlay.patch_selection)
        if index >= len(self.rectangles):
            return None
        return self.rectangles[index]["name"], tuple(self.rectangles[index]["rect"])

    def _rectangle_chosen(self, _row: int) -> None:
        item = self.rect_list.currentItem()
        index = int(item.data(Qt.UserRole)) if item is not None else None
        self.overlay.selected_rectangle = index if index is not None and index >= 0 else None
        self._update_rectangle_spots()
        self._canvas().update()

    def _zoom_to_rectangle(self, _item: QListWidgetItem) -> None:
        chosen = self._selected_rectangle()
        if chosen is not None:
            self._canvas().focus_region(QRectF(*chosen[1]), margin=1.3)

    def _update_rectangle_spots(self) -> None:
        chosen = self._selected_rectangle()
        data = self.data
        if chosen is None or data is None:
            self.rect_spots_label.setText("")
            self.rect_spots_text.clear()
            return
        name, (x, y, width, height) = chosen
        inside = (data.x >= x) & (data.x < x + width) & (data.y >= y) & (data.y < y + height)
        radius = data.spot_diameter_px / 2.0
        whole = (
            (data.x - radius >= x)
            & (data.x + radius <= x + width)
            & (data.y - radius >= y)
            & (data.y + radius <= y + height)
        )
        spots = np.flatnonzero(inside)
        spots = spots[np.lexsort((data.array_col[spots], data.array_row[spots]))]
        key = self._current_clustering()
        summary = (
            f"{name}: {len(spots):,} spot centres inside ({int(np.count_nonzero(data.in_tissue[spots])):,} "
            f"in tissue; {int(np.count_nonzero(whole)):,} spots wholly inside)."
        )
        values = None
        if key is not None:
            clusters = collections.Counter(
                str(data.clusterings[key]["values"][spot]) for spot in spots if data.in_matrix[spot]
            )
            if clusters:
                summary += f" {data.clusterings[key]['label']}: " + ", ".join(
                    f"{cluster} × {count}"
                    for cluster, count in sorted(clusters.items(), key=lambda item: _cluster_sort_key(item[0]))
                )
        if self.current_gene is not None and data.has_expression:
            values = data.gene_values(self.current_gene)
        lines = []
        for spot in spots[:5000]:
            parts = [
                str(data.barcodes[spot]),
                f"row {int(data.array_row[spot])}, col {int(data.array_col[spot])}",
                "in tissue" if data.in_tissue[spot] else "outside",
            ]
            if key is not None and data.in_matrix[spot]:
                parts.append(f"cluster {data.clusterings[key]['values'][spot]}")
            if values is not None and np.isfinite(values[spot]):
                parts.append(f"{data.genes[self.current_gene]} {values[spot]:.2f}")
            lines.append("  ".join(parts))
        self.rect_spots_label.setText(summary)
        self.rect_spots_text.setPlainText("\n".join(lines))


class LargeImageViewer(QMainWindow):
    def __init__(
        self,
        paths: Sequence[Path],
        sample_count: int,
        overview_limit: QSize,
        max_source_megapixels: float,
        initial_channel: int,
        initial_z: Optional[int],
        scene: int,
        cache_dir: Optional[Path],
        output_dir: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.paths = list(paths)
        self.sample_count = sample_count
        self.overview_limit = overview_limit
        self.max_source_pixels = max_source_megapixels * 1_000_000.0
        self.initial_channel = initial_channel
        # None opens Z stacks at the plane that is sharpest over their tissue.
        self.initial_z = initial_z
        self.scene = scene
        self.cache_dir = cache_dir
        self.output_dir = output_dir

        self.descriptor: Optional[ImageDescriptor] = None
        self.info_text = ""
        # The plane and channel the current overview was built from.
        self.overview_z = 0
        self.overview_channel = 0
        # Overview pixels (longest side at most 4096) and the glass colour.
        self.overview_rgb: Optional[np.ndarray] = None
        self.slide_background: Optional[Tuple[float, float, float]] = None
        self.auto_z_pending = False
        self.survey_start_z: Optional[int] = None
        self.batch_cancel = threading.Event()
        self.tiling = False
        self.file_token = 0
        self.view_serial = 0
        self.current_overview = QImage()
        self.sample_records: List[dict] = []
        self.overview_cancel = threading.Event()
        self.overview_pool = QThreadPool(self)
        self.overview_pool.setMaxThreadCount(1)
        self.detail_pool = QThreadPool(self)
        self.detail_pool.setMaxThreadCount(1)
        self.detail_busy = False
        self.pending_detail: Optional[Tuple[int, QRectF]] = None
        self.crop_pool = QThreadPool(self)
        self.crop_pool.setMaxThreadCount(1)
        self.crop_busy = False
        self.last_crop_dir: Optional[Path] = None
        self.focus_pool = QThreadPool(self)
        self.focus_pool.setMaxThreadCount(1)
        self.focus_busy = False
        self.visible_world_rect: Optional[QRectF] = None
        # Large PNG and JPEG images: one decode-cache build at a time.
        self.decode_pool = QThreadPool(self)
        self.decode_pool.setMaxThreadCount(1)
        self.decode_abort = threading.Event()
        # Per decode cache path: {"status": queued/running/ready/failed, ...}.
        self.decode_states: Dict[str, dict] = {}
        self.decode_serial = 0
        self.decode_reported: set = set()
        # Pixel sizes entered in the viewer for PNG and JPEG images (None: unknown).
        self.pixel_size_entries: Dict[Path, Optional[float]] = {}
        self.orientation_warned: set = set()
        self.orientation_box: Optional[QMessageBox] = None
        # The Spatial transcriptomics tab's panel, built when the tab is first opened.
        self.st_panel: Optional[SpatialPanel] = None
        self.st_scroll: Optional[QScrollArea] = None

        self.detail_timer = QTimer(self)
        self.detail_timer.setSingleShot(True)
        self.detail_timer.setInterval(300)
        self.detail_timer.timeout.connect(self._request_visible_detail)

        self._build_ui()
        self.file_combo.addItems([path.name for path in self.paths])
        self.file_combo.currentIndexChanged.connect(self._load_current_file)
        QTimer.singleShot(0, self._load_current_file)

    def _build_ui(self) -> None:
        self.setWindowTitle("GeneST Slide Explorer")
        self.resize(1540, 960)
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #101820; color: #e8f0f6;
                font-family: "Avenir Next", "Helvetica Neue", sans-serif;
                font-size: 13px;
            }
            QFrame#sidePanel {
                background-color: #16232e;
                border: 1px solid #263846;
                border-radius: 12px;
            }
            QFrame#cropCard {
                background-color: #1b2c38;
                border: 1px solid #315064;
                border-radius: 9px;
            }
            QLabel { color: #e8f0f6; background-color: transparent; }
            QLabel#sectionLabel {
                color: #88a3b5; font-size: 11px; font-weight: 700;
            }
            QPushButton, QComboBox, QSpinBox {
                background-color: #233642; color: #f4f8fa; border: 1px solid #3c5667;
                border-radius: 6px; padding: 7px 9px;
            }
            QPushButton:hover, QToolButton:hover { background-color: #2d4858; }
            QPushButton:pressed, QToolButton:pressed { background-color: #172a35; }
            QPushButton:checked {
                background-color: #157e70; border: 1px solid #39d0b7; color: white;
            }
            QPushButton#primaryButton {
                background-color: #168d7c; border: 1px solid #45d9bd;
                color: white; font-weight: 700; padding: 9px;
            }
            QPushButton#primaryButton:hover { background-color: #1aa58f; }
            QPushButton:disabled { color: #71838e; background-color: #1b2a34; }
            QToolButton {
                background-color: #233642; color: white; border: 1px solid #3c5667;
                border-radius: 6px; padding: 6px; font-size: 16px;
            }
            QComboBox::drop-down { border: 0; width: 24px; }
            QProgressBar {
                background-color: #0f1b23; border: 1px solid #314755;
                border-radius: 5px; text-align: center; min-height: 15px;
            }
            QProgressBar::chunk { background-color: #25b59d; border-radius: 4px; }
            QListWidget {
                background-color: #111d25; border: 1px solid #304653;
                border-radius: 7px; padding: 5px;
            }
            QListWidget::item:selected { background-color: #20576d; border-radius: 5px; }
            QScrollArea#sideScroll { background-color: transparent; border: none; }
            QScrollBar:vertical {
                background: #101820; width: 10px; margin: 2px;
            }
            QScrollBar::handle:vertical {
                background: #3c5667; border-radius: 4px; min-height: 28px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0; background: transparent;
            }
            QStatusBar { background-color: #0b1218; color: #cfe5f1; }
            """
        )

        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(10, 6, 10, 10)
        outer.setSpacing(6)
        # Two tabs share one canvas, so the view stays where it is when
        # switching; each tab has its own side panel.
        self.tab_bar = QTabBar()
        self.tab_bar.addTab("Patches")
        self.tab_bar.addTab("Spatial transcriptomics")
        self.tab_bar.setTabToolTip(0, "Navigate the image and export patches")
        self.tab_bar.setTabToolTip(
            1, "The same image with its 10x Visium spots: clusters, genes and QC"
        )
        self.tab_bar.setDrawBase(False)
        self.tab_bar.setExpanding(False)
        self.tab_bar.setElideMode(Qt.ElideNone)
        self.tab_bar.setFocusPolicy(Qt.NoFocus)
        tab_font = QFont(self.tab_bar.font())
        tab_font.setBold(True)
        self.tab_bar.setFont(tab_font)
        self.tab_bar.setStyleSheet(
            """
            QTabBar::tab {
                background-color: #16232e; color: #91a8b7; border: 1px solid #263846;
                border-bottom: none; border-top-left-radius: 8px;
                border-top-right-radius: 8px; padding: 6px 18px; margin-right: 4px;
            }
            QTabBar::tab:selected {
                background-color: #1f3442; color: #68dcff; border-color: #3c5667;
            }
            QTabBar::tab:hover:!selected { background-color: #1b2c38; color: #cfe5f1; }
            """
        )
        outer.addWidget(self.tab_bar)
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        outer.addLayout(layout, 1)
        self.setCentralWidget(central)

        self.canvas = LargeImageCanvas()
        self.canvas.viewport_changed.connect(self._viewport_changed)
        self.canvas.cursor_moved.connect(self._cursor_moved)
        self.canvas.selection_changed.connect(self._selection_changed)
        self.canvas.point_clicked.connect(self._canvas_clicked)
        layout.addWidget(self.canvas, 1)

        side = QFrame()
        side.setObjectName("sidePanel")
        side.setMinimumWidth(370)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(16, 16, 16, 14)
        side_layout.setSpacing(9)
        side_scroll = QScrollArea()
        side_scroll.setObjectName("sideScroll")
        side_scroll.setWidgetResizable(True)
        side_scroll.setFrameShape(QFrame.NoFrame)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        side_scroll.setFixedWidth(400)
        side_scroll.setWidget(side)
        self.side_stack = QStackedWidget()
        self.side_stack.setFixedWidth(400)
        self.side_stack.addWidget(side_scroll)
        layout.addWidget(self.side_stack)

        title = QLabel("GeneST Slide Explorer")
        title.setFont(QFont("Sans Serif", 17, QFont.Bold))
        title.setStyleSheet("color: #68dcff;")
        side_layout.addWidget(title)
        subtitle = QLabel("Navigate gigapixel images • export native-resolution patches")
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #91a8b7; padding-bottom: 4px;")
        side_layout.addWidget(subtitle)

        image_label = QLabel("IMAGE SOURCE")
        image_label.setObjectName("sectionLabel")
        side_layout.addWidget(image_label)
        self.file_combo = QComboBox()
        side_layout.addWidget(self.file_combo)

        navigation = QHBoxLayout()
        previous_button = QPushButton("← Previous")
        previous_button.clicked.connect(self._previous_file)
        next_button = QPushButton("Next →")
        next_button.clicked.connect(self._next_file)
        open_button = QPushButton("＋ Open")
        open_button.clicked.connect(self._open_file_dialog)
        navigation.addWidget(previous_button)
        navigation.addWidget(next_button)
        navigation.addWidget(open_button)
        side_layout.addLayout(navigation)

        self.info_label = QLabel("Loading metadata…")
        self.info_label.setWordWrap(True)
        self.info_label.setStyleSheet(
            "color: #b9cbd6; padding: 7px 9px; background: #111d25; "
            "border-radius: 6px;"
        )
        side_layout.addWidget(self.info_label)

        # Full-resolution decoding of large PNG and JPEG images.
        self.decode_label = QLabel("")
        self.decode_label.setWordWrap(True)
        self.decode_label.setStyleSheet("color: #8ea5b4; font-size: 11px;")
        self.decode_label.hide()
        side_layout.addWidget(self.decode_label)

        dimensions = QHBoxLayout()
        dimensions.addWidget(QLabel("Channel"))
        self.channel_spin = QSpinBox()
        dimensions.addWidget(self.channel_spin)
        dimensions.addWidget(QLabel("Z plane"))
        self.z_spin = QSpinBox()
        dimensions.addWidget(self.z_spin)
        self.auto_z_button = QPushButton("Sharpest")
        self.auto_z_button.setToolTip(
            "Find the sharpest Z plane for the selected area, or for the visible "
            "area when zoomed in, and show it"
        )
        self.auto_z_button.setEnabled(False)
        self.auto_z_button.clicked.connect(self._find_sharpest_z)
        dimensions.addWidget(self.auto_z_button)
        side_layout.addLayout(dimensions)
        self.channel_spin.valueChanged.connect(self._dimension_changed)
        self.z_spin.valueChanged.connect(self._dimension_changed)

        self.focus_label = QLabel("")
        self.focus_label.setWordWrap(True)
        self.focus_label.setStyleSheet("color: #8ea5b4;")
        self.focus_label.hide()
        side_layout.addWidget(self.focus_label)

        buttons = QHBoxLayout()
        zoom_out_button = QToolButton()
        zoom_out_button.setText("−")
        zoom_out_button.setToolTip("Zoom out")
        zoom_out_button.clicked.connect(lambda: self.canvas.zoom_by(1.55))
        # Lambdas, because clicked(bool) would pass False as emit_signal.
        fit_button = QPushButton("Fit image")
        fit_button.setToolTip("Show the whole image")
        fit_button.clicked.connect(lambda: self.canvas.fit_to_image())
        fill_button = QPushButton("Fill view")
        fill_button.setToolTip(
            "Fill the image area, starting at the top of the image; "
            "swipe, drag, or use the arrow keys to see the rest"
        )
        fill_button.clicked.connect(lambda: self.canvas.fill_canvas())
        zoom_in_button = QToolButton()
        zoom_in_button.setText("+")
        zoom_in_button.setToolTip("Zoom in")
        zoom_in_button.clicked.connect(lambda: self.canvas.zoom_by(0.65))
        buttons.addWidget(zoom_out_button)
        buttons.addWidget(fit_button)
        buttons.addWidget(fill_button)
        buttons.addWidget(zoom_in_button)
        side_layout.addLayout(buttons)

        crop_card = QFrame()
        crop_card.setObjectName("cropCard")
        crop_layout = QVBoxLayout(crop_card)
        crop_layout.setContentsMargins(12, 11, 12, 12)
        crop_layout.setSpacing(8)
        crop_title = QLabel("PATCH EXPORT")
        crop_title.setObjectName("sectionLabel")
        crop_layout.addWidget(crop_title)

        crop_hint = QLabel(
            "Turn on selection, then click to place a patch of the chosen size, "
            "or drag a rectangle anywhere on the image."
        )
        crop_hint.setWordWrap(True)
        crop_hint.setStyleSheet("color: #a8bbc7;")
        crop_layout.addWidget(crop_hint)

        crop_buttons = QHBoxLayout()
        self.crop_mode_button = QPushButton("✥  Select area")
        self.crop_mode_button.setCheckable(True)
        self.crop_mode_button.setShortcut("C")
        self.crop_mode_button.setToolTip("Crop mode (C)")
        self.crop_mode_button.toggled.connect(self._set_crop_mode)
        self.whole_image_button = QPushButton("Whole image")
        self.whole_image_button.setToolTip("Select the entire image, e.g. to tile all its tissue")
        self.whole_image_button.clicked.connect(self._select_whole_image)
        self.clear_crop_button = QPushButton("Clear")
        self.clear_crop_button.setEnabled(False)
        self.clear_crop_button.clicked.connect(self.canvas.clear_selection)
        crop_buttons.addWidget(self.crop_mode_button, 1)
        crop_buttons.addWidget(self.whole_image_button)
        crop_buttons.addWidget(self.clear_crop_button)
        crop_layout.addLayout(crop_buttons)

        self.crop_coordinates_label = QLabel("No area selected")
        self.crop_coordinates_label.setWordWrap(True)
        self.crop_coordinates_label.setStyleSheet(
            "color: #8ea5b4; background: #10202a; border-radius: 5px; padding: 8px;"
        )
        crop_layout.addWidget(self.crop_coordinates_label)

        options_grid = QGridLayout()
        options_grid.setHorizontalSpacing(8)
        options_grid.setVerticalSpacing(6)
        options_grid.setColumnStretch(1, 1)
        self.focus_combo = QComboBox()
        for key, label, tooltip in FOCUS_MODES:
            self.focus_combo.addItem(label, key)
            self.focus_combo.setItemData(
                self.focus_combo.count() - 1, tooltip, Qt.ToolTipRole
            )
        self.focus_combo.setCurrentIndex(1)
        self.scale_combo = QComboBox()
        for factor in DOWNSAMPLE_FACTORS:
            self.scale_combo.addItem(f"{factor}×", ("factor", factor))
        for target in TARGET_PIXEL_SIZES_UM:
            self.scale_combo.addItem(f"{target:g} µm/px", ("target", target))
        # Default: 0.25 µm/px, one scale for CZI and SVS patches.
        self.scale_combo.setCurrentIndex(len(DOWNSAMPLE_FACTORS))
        self.scale_combo.setToolTip(
            "Output pixel size. µm/px targets shrink by area averaging; "
            "images within 3 % of the target keep their native pixels."
        )
        self.patch_size_spin = QSpinBox()
        self.patch_size_spin.setRange(64, 8192)
        self.patch_size_spin.setSingleStep(64)
        self.patch_size_spin.setValue(DEFAULT_PATCH_SIZE)
        self.patch_size_spin.setSuffix(" px")
        self.patch_size_spin.setToolTip(
            "Output width and height of a patch placed by clicking, and of every tile"
        )
        self.format_combo = QComboBox()
        for key, (label, _suffixes, _lossless) in OUTPUT_FORMATS.items():
            self.format_combo.addItem(label, key)
        self.quality_spin = QSpinBox()
        self.quality_spin.setRange(50, 100)
        self.quality_spin.setValue(DEFAULT_JPEG_QUALITY)
        self.quality_spin.setEnabled(False)
        # Shown for PNG and JPEG images only, which store no trusted pixel size.
        self.pixel_size_spin = QDoubleSpinBox()
        self.pixel_size_spin.setRange(0.0, 1000.0)
        self.pixel_size_spin.setDecimals(4)
        self.pixel_size_spin.setSingleStep(0.01)
        self.pixel_size_spin.setSuffix(" µm/px")
        self.pixel_size_spin.setSpecialValueText("unknown")
        # Apply on Enter or leaving the box, not on every keystroke.
        self.pixel_size_spin.setKeyboardTracking(False)
        self.pixel_size_spin.setToolTip(
            "PNG and JPEG files store no trusted pixel size. Enter it to use the "
            "µm/px scales; the JSON records that it was entered in the viewer. "
            "0 = unknown."
        )
        self.pixel_size_label = QLabel("Pixel size")
        option_rows = (
            ("Focus", self.focus_combo),
            (self.pixel_size_label, self.pixel_size_spin),
            ("Scale", self.scale_combo),
            ("Patch size", self.patch_size_spin),
            ("Format", self.format_combo),
            ("JPEG quality", self.quality_spin),
        )
        for row, (label, widget) in enumerate(option_rows):
            options_grid.addWidget(
                label if isinstance(label, QLabel) else QLabel(label), row, 0
            )
            options_grid.addWidget(widget, row, 1)
        self.pixel_size_label.hide()
        self.pixel_size_spin.hide()
        self.white_balance_check = QCheckBox("White balance: make the glass neutral grey")
        self.white_balance_check.setToolTip(
            "Scale R, G and B so this slide's empty glass becomes grey "
            f"{WHITE_BALANCE_TARGET:.0f}. Removes the scanner's colour cast; the "
            "glass colour is recorded in the JSON either way."
        )
        options_grid.addWidget(self.white_balance_check, len(option_rows), 0, 1, 2)
        crop_layout.addLayout(options_grid)
        self.focus_combo.currentIndexChanged.connect(self._export_options_changed)
        self.scale_combo.currentIndexChanged.connect(self._export_options_changed)
        self.patch_size_spin.valueChanged.connect(self._export_options_changed)
        self.format_combo.currentIndexChanged.connect(self._export_options_changed)
        self.quality_spin.valueChanged.connect(self._export_options_changed)
        self.white_balance_check.toggled.connect(self._export_options_changed)
        self.pixel_size_spin.valueChanged.connect(self._pixel_size_edited)

        export_hint = QLabel(
            "For segmentation training use a sharp focus mode and PNG. JPEG at "
            "quality 95 is about 3× smaller with little loss; lower qualities "
            "blur nuclear and membrane edges."
        )
        export_hint.setWordWrap(True)
        export_hint.setStyleSheet("color: #7f98a8; font-size: 11px;")
        crop_layout.addWidget(export_hint)

        folder_row = QHBoxLayout()
        self.output_dir_label = QLabel()
        self.output_dir_label.setWordWrap(True)
        self.output_dir_label.setStyleSheet("color: #a8bbc7; font-size: 11px;")
        folder_button = QPushButton("Folder…")
        folder_button.setToolTip("Folder for saved patches (one subfolder per image)")
        folder_button.clicked.connect(self._choose_output_dir)
        folder_row.addWidget(self.output_dir_label, 1)
        folder_row.addWidget(folder_button)
        crop_layout.addLayout(folder_row)
        self._show_output_dir()

        self.save_crop_button = QPushButton("Save patch")
        self.save_crop_button.setObjectName("primaryButton")
        self.save_crop_button.setEnabled(False)
        self.save_crop_button.setShortcut("Ctrl+S")
        self.save_crop_button.setToolTip("Save the selection into the output folder (Ctrl+S)")
        self.save_crop_button.clicked.connect(self._save_selected_crop)
        crop_layout.addWidget(self.save_crop_button)

        tiling_title = QLabel("TILING")
        tiling_title.setObjectName("sectionLabel")
        crop_layout.addWidget(tiling_title)
        tiling_grid = QGridLayout()
        tiling_grid.setHorizontalSpacing(8)
        tiling_grid.setVerticalSpacing(6)
        tiling_grid.setColumnStretch(1, 1)
        self.min_tissue_spin = QSpinBox()
        self.min_tissue_spin.setRange(0, 100)
        self.min_tissue_spin.setValue(int(DEFAULT_MIN_TISSUE * 100))
        self.min_tissue_spin.setSuffix(" %")
        self.min_tissue_spin.setToolTip("Skip tiles with less tissue than this")
        self.overlap_spin = QSpinBox()
        self.overlap_spin.setRange(0, 75)
        self.overlap_spin.setValue(0)
        self.overlap_spin.setSuffix(" %")
        self.overlap_spin.setToolTip(
            "Overlap of neighbouring tiles; 0 % avoids near-duplicate training patches"
        )
        tiling_grid.addWidget(QLabel("Min. tissue"), 0, 0)
        tiling_grid.addWidget(self.min_tissue_spin, 0, 1)
        tiling_grid.addWidget(QLabel("Overlap"), 1, 0)
        tiling_grid.addWidget(self.overlap_spin, 1, 1)
        self.skip_focus_check = QCheckBox("Skip tiles whose focus is outside the Z stack")
        self.skip_focus_check.setChecked(True)
        self.skip_focus_check.setToolTip(
            "Z stacks only: skip a tile when its sharpest plane overall is the top "
            "or bottom plane. Its real focus then lies outside the stack, and "
            "every plane, and so every merge, is blurred."
        )
        tiling_grid.addWidget(self.skip_focus_check, 2, 0, 1, 2)
        crop_layout.addLayout(tiling_grid)
        self.min_tissue_spin.valueChanged.connect(self._export_options_changed)
        self.overlap_spin.valueChanged.connect(self._export_options_changed)

        self.tile_button = QPushButton("Tile selection into patches")
        self.tile_button.setObjectName("primaryButton")
        self.tile_button.setEnabled(False)
        self.tile_button.setToolTip(
            "Cut the selection into patches of the chosen size and save those that "
            "pass the checks, with a CSV listing every tile"
        )
        self.tile_button.clicked.connect(self._tile_selection)
        crop_layout.addWidget(self.tile_button)
        self.cancel_tiles_button = QPushButton("Cancel tiling")
        self.cancel_tiles_button.clicked.connect(self._cancel_tiling)
        self.cancel_tiles_button.hide()
        crop_layout.addWidget(self.cancel_tiles_button)

        self.crop_progress = QProgressBar()
        self.crop_progress.setRange(0, 0)
        self.crop_progress.setTextVisible(False)
        self.crop_progress.hide()
        crop_layout.addWidget(self.crop_progress)
        self.export_status_label = QLabel("")
        self.export_status_label.setWordWrap(True)
        self.export_status_label.setStyleSheet("color: #8ea5b4; font-size: 11px;")
        self.export_status_label.hide()
        crop_layout.addWidget(self.export_status_label)
        side_layout.addWidget(crop_card)

        self.progress_label = QLabel("Whole-image overview")
        side_layout.addWidget(self.progress_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, max(1, self.sample_count))
        self.progress.setValue(0)
        side_layout.addWidget(self.progress)

        samples_title = QLabel("NAVIGATOR")
        samples_title.setObjectName("sectionLabel")
        side_layout.addWidget(samples_title)
        self.sample_list = QListWidget()
        self.sample_list.setViewMode(QListView.IconMode)
        self.sample_list.setResizeMode(QListView.Adjust)
        self.sample_list.setMovement(QListView.Static)
        self.sample_list.setIconSize(QSize(128, 96))
        self.sample_list.setGridSize(QSize(150, 128))
        self.sample_list.itemDoubleClicked.connect(self._focus_sample_item)
        self.sample_list.setMaximumHeight(150)
        self.sample_list.setMinimumHeight(115)
        side_layout.addWidget(self.sample_list)
        center_button = QPushButton("Focus selected navigator item")
        center_button.clicked.connect(self._focus_selected_sample)
        side_layout.addWidget(center_button)

        instructions = QLabel(
            "Mouse wheel / pinch / ⌘-swipe: zoom  •  Drag / two-finger swipe: pan\n"
            "Crop mode: click to place a patch, drag to select  •  Middle-drag: pan\n"
            "Arrows, Page Up/Down, Home/End: move  •  Double-click: inspect location\n\n"
            "The overview appears first; source pixels stream in as you zoom. "
            "Exports always read level 0, independent of the current zoom; "
            "Scale shrinks the patch afterwards."
        )
        instructions.setWordWrap(True)
        instructions.setStyleSheet("color: #aeb4ba; padding-top: 5px;")
        side_layout.addWidget(instructions)

        self.cursor_label = QLabel("Cursor —")
        self.cursor_label.setStyleSheet("color: #7f98a8;")
        side_layout.addWidget(self.cursor_label)

        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")
        # Always visible in both tabs, right of the status messages.
        self.footer_label = QLabel(FOOTER_TEXT)
        self.footer_label.setObjectName("footerLabel")
        self.footer_label.setStyleSheet(
            "color: #6c8495; font-size: 11px; padding: 0 10px 0 16px;"
        )
        self.statusBar().addPermanentWidget(self.footer_label)
        self.tab_bar.currentChanged.connect(self._switch_tab)

    def _spatial_tab_active(self) -> bool:
        return self.st_panel is not None and self.tab_bar.currentIndex() == 1

    def _switch_tab(self, index: int) -> None:
        """Show the Patches or the Spatial transcriptomics side panel on the shared canvas."""

        if index == 1:
            if self.st_panel is None:
                self.st_panel = SpatialPanel(self)
                scroll = QScrollArea()
                scroll.setObjectName("sideScroll")
                scroll.setWidgetResizable(True)
                scroll.setFrameShape(QFrame.NoFrame)
                scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
                scroll.setFixedWidth(400)
                scroll.setWidget(self.st_panel)
                self.st_scroll = scroll
                self.side_stack.addWidget(scroll)
                self.canvas.view_clicked.connect(self.st_panel.spot_clicked)
            self.side_stack.setCurrentWidget(self.st_scroll)
            # Clicks select spots here; crop mode returns with the Patches tab.
            self.canvas.set_crop_mode(False)
            self.canvas.overlay = self.st_panel.overlay
            self.st_panel.activate()
            self.statusBar().showMessage(
                "Spatial transcriptomics — drag to pan, wheel or pinch to zoom, click a "
                "spot for its details"
            )
        else:
            self.side_stack.setCurrentIndex(0)
            self.canvas.overlay = None
            if self.st_panel is not None:
                self.st_panel.deactivate()
            # Restores the canvas's crop mode and its usual status message.
            self._set_crop_mode(self.crop_mode_button.isChecked())
        self.canvas.update()

    def _notify_spatial(self) -> None:
        """Tell the Spatial transcriptomics tab (if it was ever opened) about a new image."""

        if self.st_panel is not None:
            self.st_panel.image_changed(self.descriptor)

    def _set_crop_mode(self, enabled: bool) -> None:
        self.canvas.set_crop_mode(enabled)
        self.crop_mode_button.setText(
            "✓  Selecting" if enabled else "✥  Select area"
        )
        if enabled:
            self.statusBar().showMessage(
                "Crop mode is active — click to place a patch, or drag to select an area; "
                "swipe with two fingers or middle-drag to pan"
            )
        else:
            self.statusBar().showMessage(
                "Navigation mode — drag or swipe to pan; use the wheel or pinch to zoom"
            )

    def _scale_factor(self, options: ExportOptions) -> float:
        assert self.descriptor is not None
        if (
            self.descriptor.backend == "pillow"
            and options.target_pixel_size_um is not None
            and not self.descriptor.pixel_size_um
        ):
            raise ValueError(
                f"This {self.descriptor.file_format} image has no known pixel size, so "
                f"it cannot be exported at {options.target_pixel_size_um:g} µm/px. Enter "
                "the pixel size in the Pixel size box or start the viewer with "
                "--pixel-size-um, or choose native, 2x or 4x smaller."
            )
        return source_pixels_per_output_pixel(self.descriptor.pixel_size_um, options)

    def _tile_grid(
        self, region: Tuple[int, int, int, int], side: int
    ) -> Tuple[int, int, int]:
        """Columns, rows, and stride of the tiles that fit in ``region``."""

        stride = max(1, int(round(side * (1.0 - self.overlap_spin.value() / 100.0))))
        _x, _y, width, height = region
        if width < side or height < side:
            return 0, 0, stride
        return (width - side) // stride + 1, (height - side) // stride + 1, stride

    def _selection_changed(
        self, region: Optional[Tuple[int, int, int, int]]
    ) -> None:
        has_selection = region is not None
        self.clear_crop_button.setEnabled(has_selection and not self.crop_busy)
        self.save_crop_button.setEnabled(has_selection and not self.crop_busy)
        self.tile_button.setEnabled(has_selection and not self.crop_busy)
        if region is None or self.descriptor is None:
            self.crop_coordinates_label.setText("No area selected")
            return

        x, y, width, height = region
        absolute_x = x + self.descriptor.offset_x
        absolute_y = y + self.descriptor.offset_y
        raw_bytes = width * height * 3
        lines = [
            f"Relative: x {x:,}, y {y:,}",
            f"Size: {width:,} × {height:,} px  ({human_bytes(raw_bytes)} RGB)",
        ]
        if self.descriptor.offset_x or self.descriptor.offset_y:
            lines.append(
                f"CZI mosaic: x {absolute_x:,}, y {absolute_y:,}"
            )
        try:
            factor = self._scale_factor(self._export_options())
        except ValueError as exc:
            lines.append(str(exc))
        else:
            source_width, _source_height, output_width, output_height = plan_export(
                width, height, factor
            )
            output_line = f"Output: {output_width:,} × {output_height:,} px"
            if self.descriptor.pixel_size_um and output_width:
                output_line += (
                    f" at {self.descriptor.pixel_size_um * source_width / output_width:.3f} µm/px"
                )
            lines.append(output_line)
            side = patch_source_size(self.patch_size_spin.value(), factor)
            columns, rows, _stride = self._tile_grid(region, side)
            if columns * rows > 1:
                lines.append(
                    f"Tiling: up to {columns * rows:,} patches of "
                    f"{self.patch_size_spin.value()} px ({side:,} source px)"
                )
        lines.append("Level 0 • right/bottom coordinates are exclusive")
        self.crop_coordinates_label.setText("\n".join(lines))

    def _export_options(self) -> ExportOptions:
        kind, value = self.scale_combo.currentData()
        return ExportOptions(
            focus_mode=(
                self.focus_combo.currentData()
                if self.focus_combo.isEnabled()
                else "current"
            ),
            downsample=int(value) if kind == "factor" else 1,
            output_format=self.format_combo.currentData(),
            jpeg_quality=self.quality_spin.value(),
            target_pixel_size_um=float(value) if kind == "target" else None,
            white_balance=self.white_balance_check.isChecked(),
        )

    def _export_options_changed(self, _value: int = 0) -> None:
        self.quality_spin.setEnabled(
            self.format_combo.currentData() in {"tiff_jpeg", "jpeg"}
        )
        self._selection_changed(self.canvas.selected_pixel_region())

    def _update_export_controls(self) -> None:
        """Adapt the export options to the newly loaded image."""

        if self.descriptor is None:
            return
        has_z_stack = len(self.descriptor.z_planes()) > 1
        self.focus_combo.setEnabled(has_z_stack)
        self.focus_combo.setToolTip(
            "" if has_z_stack else "This image has no Z stack; its single plane is exported."
        )
        self.skip_focus_check.setEnabled(has_z_stack)
        self.auto_z_button.setEnabled(has_z_stack and not self.focus_busy)
        self.focus_label.hide()
        is_pillow = self.descriptor.backend == "pillow"
        self.pixel_size_label.setVisible(is_pillow)
        self.pixel_size_spin.setVisible(is_pillow)
        if is_pillow:
            self.pixel_size_spin.blockSignals(True)
            self.pixel_size_spin.setValue(self.descriptor.pixel_size_um or 0.0)
            self.pixel_size_spin.blockSignals(False)
        pixel_size = self.descriptor.pixel_size_um
        model = self.scale_combo.model()
        preferred = 0
        for index in range(self.scale_combo.count()):
            kind, value = self.scale_combo.itemData(index)
            enabled = True
            if kind == "factor":
                label = "1× native" if value == 1 else f"1/{value} ({value}× smaller)"
                if pixel_size:
                    label += f" · {pixel_size * value:.3f} µm/px"
            else:
                try:
                    factor = self._scale_factor(ExportOptions(target_pixel_size_um=value))
                except ValueError:
                    enabled = False
                    label = f"{value:g} µm/px (not available for this image)"
                    if is_pillow and not pixel_size:
                        label = f"{value:g} µm/px (enter the pixel size first)"
                else:
                    if factor == 1.0:
                        label = f"{value:g} µm/px (native {pixel_size:.3f})"
                    else:
                        label = f"{value:g} µm/px ({factor:.2f}× smaller)"
                    if value == TARGET_PIXEL_SIZES_UM[0]:
                        preferred = index
            self.scale_combo.setItemText(index, label)
            model.item(index).setEnabled(enabled)
        if not model.item(self.scale_combo.currentIndex()).isEnabled():
            self.scale_combo.setCurrentIndex(preferred)

    def _pixel_size_edited(self, value: float) -> None:
        """Apply a pixel size entered for the current PNG or JPEG image."""

        if self.descriptor is None or self.descriptor.backend != "pillow":
            return
        pixel_size = float(value) if value > 0 else None
        self.pixel_size_entries[self.descriptor.path] = pixel_size
        if pixel_size == self.descriptor.pixel_size_um:
            return
        self.descriptor = dataclasses.replace(
            self.descriptor,
            pixel_size_um=pixel_size,
            pixel_size_origin=PIXEL_SIZE_ORIGIN_GUI if pixel_size else None,
        )
        self.info_text = self._compose_info_text(self.descriptor)
        self._show_info_text()
        self._update_export_controls()
        self._selection_changed(self.canvas.selected_pixel_region())
        self.statusBar().showMessage(
            f"Pixel size set to {pixel_size:.4f} µm/px for {self.descriptor.path.name}"
            if pixel_size
            else f"Pixel size of {self.descriptor.path.name} is unknown; "
            "µm/px scales are off"
        )

    def _canvas_clicked(self, point: Tuple[float, float]) -> None:
        """Place a square patch of the chosen output size around a click."""

        if self.descriptor is None or self.crop_busy:
            return
        try:
            factor = self._scale_factor(self._export_options())
        except ValueError as exc:
            self.statusBar().showMessage(str(exc))
            return
        side = patch_source_size(self.patch_size_spin.value(), factor)
        width = min(side, self.descriptor.width)
        height = min(side, self.descriptor.height)
        x = int(round(point[0] - width / 2.0))
        y = int(round(point[1] - height / 2.0))
        x = min(max(0, x), self.descriptor.width - width)
        y = min(max(0, y), self.descriptor.height - height)
        self.canvas.set_selection((x, y, width, height))

    def _select_whole_image(self) -> None:
        if self.descriptor is not None and not self.crop_busy:
            self.canvas.set_selection((0, 0, self.descriptor.width, self.descriptor.height))

    def _show_output_dir(self) -> None:
        if self.output_dir is None:
            self.output_dir_label.setText("Output folder: asked on first save")
        else:
            self.output_dir_label.setText(f"Output folder: {self.output_dir}")

    def _choose_output_dir(self) -> bool:
        if self.output_dir is not None:
            start = self.output_dir
        elif self.descriptor is not None:
            start = self.descriptor.path.parent
        else:
            start = Path.home()
        directory = QFileDialog.getExistingDirectory(
            self, "Folder for saved patches (one subfolder per image)", str(start)
        )
        if not directory:
            return False
        self.output_dir = Path(directory)
        self._show_output_dir()
        return True

    def _patch_dir(self) -> Optional[Path]:
        """This image's subfolder of the output folder, created if needed."""

        assert self.descriptor is not None
        if self.output_dir is None and not self._choose_output_dir():
            return None
        assert self.output_dir is not None
        directory = self.output_dir / output_stem(self.descriptor.path)
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            QMessageBox.critical(self, "Cannot create the output folder", str(exc))
            return None
        return directory

    def _background_for(self, options: ExportOptions) -> Optional[Tuple[float, float, float]]:
        """The glass colour, or None after telling the user why it is missing."""

        if self.slide_background is None and options.white_balance:
            QMessageBox.warning(
                self,
                "Glass colour not measured yet",
                "White balance needs this slide's glass colour, which is measured "
                "on the overview. Wait until the overview is complete, or turn "
                "white balance off.",
            )
        return self.slide_background

    def _patch_metadata(
        self,
        region: Tuple[int, int, int, int],
        output_size: Tuple[int, int],
        options: ExportOptions,
        output_path: Path,
    ) -> dict:
        assert self.descriptor is not None
        x, y, width, height = region
        absolute_x = x + self.descriptor.offset_x
        absolute_y = y + self.descriptor.offset_y
        pixel_size = self.descriptor.pixel_size_um
        z_planes = self.descriptor.z_planes()
        _label, _suffixes, lossless = OUTPUT_FORMATS[options.output_format]
        shrink = width / output_size[0]
        metadata = {
            "schema": "GeneST patch export v3",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_image": str(self.descriptor.path),
            "source_backend": self.descriptor.backend,
            "source_scene": self.descriptor.scene,
            "source_channel": self.channel_spin.value(),
            "source_z_plane": self.z_spin.value() if z_planes else None,
            "source_z_planes_available": len(z_planes) or 1,
            "source_pixel_size_um": pixel_size,
            "source_dimensions": {
                "width": self.descriptor.width,
                "height": self.descriptor.height,
                "mosaic_origin_x": self.descriptor.offset_x,
                "mosaic_origin_y": self.descriptor.offset_y,
            },
            "crop_relative_to_image": {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "right_exclusive": x + width,
                "bottom_exclusive": y + height,
            },
            "crop_in_source_coordinate_space": {
                "x": absolute_x,
                "y": absolute_y,
                "width": width,
                "height": height,
                "right_exclusive": absolute_x + width,
                "bottom_exclusive": absolute_y + height,
            },
            "resolution_level": 0,
            "spatial_scale": output_size[0] / width,
            "pixel_encoding": "uint8 RGB",
            "export": {
                "focus_mode": options.focus_mode,
                "downsample_factor": round(shrink, 5),
                "downsample_method": "area average" if shrink != 1 else None,
                "target_pixel_size_um": options.target_pixel_size_um,
                "output_pixel_size_um": (
                    round(pixel_size * shrink, 5) if pixel_size else None
                ),
                "output_format": options.output_format,
                "encoding": describe_encoding(options),
                "lossless": lossless,
                "jpeg_quality": None if lossless else options.jpeg_quality,
            },
            "output_image": str(output_path),
        }
        if self.descriptor.backend == "pillow":
            # Added fields only; the fields above mean the same for every backend.
            metadata.update(pillow_metadata_fields(self.descriptor))
        return metadata

    def _output_path(
        self, directory: Path, region: Tuple[int, int, int, int], options: ExportOptions
    ) -> Path:
        assert self.descriptor is not None
        x, y, width, height = region
        tag = export_tag(options, self.descriptor.z_planes(), self.z_spin.value())
        suffix = OUTPUT_FORMATS[options.output_format][1][0]
        return directory / (
            f"{output_stem(self.descriptor.path)}_x{x}_y{y}_w{width}_h{height}{tag}{suffix}"
        )

    def _set_busy(self, busy: bool, tiling: bool = False) -> None:
        self.crop_busy = busy
        self.tiling = busy and tiling
        self.crop_mode_button.setEnabled(not busy)
        self.whole_image_button.setEnabled(not busy)
        self.cancel_tiles_button.setVisible(self.tiling)
        self.cancel_tiles_button.setEnabled(True)
        if busy:
            self.crop_progress.setRange(0, 0)
            self.crop_progress.show()
            self.save_crop_button.setEnabled(False)
            self.tile_button.setEnabled(False)
            self.clear_crop_button.setEnabled(False)
        else:
            self.crop_progress.hide()
            self._selection_changed(self.canvas.selected_pixel_region())

    def _save_selected_crop(self) -> None:
        if self.crop_busy or self.descriptor is None:
            return
        region = self.canvas.selected_pixel_region()
        if region is None:
            return
        if not self._full_resolution_ready():
            QMessageBox.information(
                self, "Full resolution not ready", self._decode_wait_message()
            )
            return
        options = self._export_options()
        try:
            factor = self._scale_factor(options)
        except ValueError as exc:
            QMessageBox.warning(self, "Scale not available", str(exc))
            return
        x, y, selected_width, selected_height = region
        width, height, output_width, output_height = plan_export(
            selected_width, selected_height, factor
        )
        if width == 0 or height == 0:
            QMessageBox.warning(
                self,
                "Selection too small",
                f"Select at least {factor:g} × {factor:g} pixels for this scale.",
            )
            return
        region = (x, y, width, height)
        z_planes = self.descriptor.z_planes()
        raw_bytes = width * height * 3
        if options.focus_mode == "extended":
            planes_in_memory = (
                len(z_planes)
                if raw_bytes * len(z_planes) <= EXTENDED_FOCUS_MEMORY_BUDGET
                else 1
            )
            working_bytes = raw_bytes * (planes_in_memory + 6)
        else:
            working_bytes = raw_bytes * 3
        if raw_bytes >= 512 * 1024 * 1024 or working_bytes >= 3 * 1024 ** 3:
            merging = (
                f" while it merges {len(z_planes)} Z planes"
                if options.focus_mode == "extended"
                else ""
            )
            answer = QMessageBox.warning(
                self,
                "Large patch export",
                f"This selection is {width:,} × {height:,} pixels. The RGB result "
                f"alone is {human_bytes(raw_bytes)}, and the export can temporarily "
                f"use about {human_bytes(working_bytes)} of memory{merging}."
                "\n\nContinue with the export?",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if answer != QMessageBox.Yes:
                return

        background = self._background_for(options)
        if options.white_balance and background is None:
            return
        directory = self._patch_dir()
        if directory is None:
            return
        output_path = self._output_path(directory, region, options)
        metadata = self._patch_metadata(
            region, (output_width, output_height), options, output_path
        )
        if (selected_width, selected_height) != (width, height):
            metadata["export"]["selection_trimmed_px"] = {
                "width": selected_width - width,
                "height": selected_height - height,
            }

        self._set_busy(True)
        worker = CropWorker(
            descriptor=self.descriptor,
            selectors=self._current_selectors(),
            relative_region=region,
            output_size=(output_width, output_height),
            output_path=output_path,
            metadata=metadata,
            options=options,
            background=background,
        )
        worker.signals.progress.connect(self._crop_progress_changed)
        worker.signals.finished.connect(self._crop_finished)
        self.crop_pool.start(worker)
        self.statusBar().showMessage(
            f"Exporting {width:,} × {height:,} original pixels…"
        )

    def _crop_progress_changed(self, message: str) -> None:
        self.statusBar().showMessage(message)

    def _crop_finished(self, payload: dict) -> None:
        self._set_busy(False)
        if "error" in payload:
            self.statusBar().showMessage("Patch export failed")
            QMessageBox.critical(
                self,
                "Could not save patch",
                "The patch could not be saved.\n\n" + payload["error"],
            )
            return

        output_path = Path(payload["output_path"])
        output_width, output_height = payload["output_size"]
        if payload["focus_mode"] == "extended" and payload["z_plane_used"] is None:
            focus_text = "extended focus"
        elif payload["focus_mode"] == "best_plane" and payload["z_plane_used"] is not None:
            focus_text = f"sharpest plane Z {payload['z_plane_used']}"
        elif payload["z_plane_used"] is not None:
            focus_text = f"Z plane {payload['z_plane_used']}"
        else:
            focus_text = "single plane"
        quality = payload.get("quality", {})
        notes = []
        if quality.get("focus_outside_stack"):
            notes.append("its sharpest plane is the top or bottom of the Z stack, so it may be blurred")
        if quality.get("outside_scan_fraction", 0.0) > MAX_OUTSIDE_SCAN:
            notes.append("it reaches outside the scanned area")
        if "tissue_fraction" in quality:
            focus_text += f", {quality['tissue_fraction']:.0%} tissue"
        message = f"Saved {output_path.name}: {output_width:,} × {output_height:,} px, {focus_text}."
        if notes:
            message += " Check it: " + "; ".join(notes) + "."
        self.export_status_label.setText(message)
        self.export_status_label.show()
        self.statusBar().showMessage(f"Saved patch: {output_path.name}")

    def _tile_selection(self) -> None:
        if self.crop_busy or self.descriptor is None:
            return
        region = self.canvas.selected_pixel_region()
        if region is None:
            self.statusBar().showMessage("Select an area, or press Whole image, to tile it")
            return
        if not self._full_resolution_ready():
            QMessageBox.information(
                self, "Full resolution not ready", self._decode_wait_message()
            )
            return
        options = self._export_options()
        try:
            factor = self._scale_factor(options)
        except ValueError as exc:
            QMessageBox.warning(self, "Scale not available", str(exc))
            return
        patch = self.patch_size_spin.value()
        side = patch_source_size(patch, factor)
        columns, rows, stride = self._tile_grid(region, side)
        if columns == 0:
            QMessageBox.warning(
                self,
                "Selection smaller than one patch",
                f"A {patch} px patch at this scale covers {side:,} × {side:,} source "
                "pixels. Select a larger area.",
            )
            return
        if self.slide_background is None or self.overview_rgb is None:
            QMessageBox.warning(
                self,
                "Overview not ready",
                "Tiling finds tissue on the overview. Wait until the overview is complete.",
            )
            return
        background = self.slide_background
        directory = self._patch_dir()
        if directory is None:
            return

        # Skip cells that the overview shows to be glass, without reading them;
        # the tissue check on the real pixels follows in export_patch().
        min_tissue = self.min_tissue_spin.value() / 100.0
        mask = overview_tissue_mask(self.overview_rgb, background)
        scale_x = mask.shape[1] / self.descriptor.width
        scale_y = mask.shape[0] / self.descriptor.height
        checks = TileChecks(
            min_tissue=min_tissue,
            skip_out_of_focus=self.skip_focus_check.isChecked(),
        )
        selectors = self._current_selectors()
        batch = datetime.now().strftime("%Y%m%d-%H%M%S")
        x0, y0, _width, _height = region
        jobs = []
        skipped = 0
        for row in range(rows):
            for column in range(columns):
                x, y = x0 + column * stride, y0 + row * stride
                cells = mask[
                    int(y * scale_y) : max(int(y * scale_y) + 1, int(math.ceil((y + side) * scale_y))),
                    int(x * scale_x) : max(int(x * scale_x) + 1, int(math.ceil((x + side) * scale_x))),
                ]
                if cells.size == 0 or cells.mean() < 0.5 * min_tissue:
                    skipped += 1
                    continue
                tile = (x, y, side, side)
                output_path = self._output_path(directory, tile, options)
                metadata = self._patch_metadata(tile, (patch, patch), options, output_path)
                metadata["tile"] = {
                    "batch": batch,
                    "row": row,
                    "column": column,
                    "stride_px": stride,
                    "tiled_selection": list(region),
                }
                jobs.append(
                    dict(
                        descriptor=self.descriptor,
                        selectors=selectors,
                        relative_region=tile,
                        output_size=(patch, patch),
                        options=options,
                        background=background,
                        output_path=output_path,
                        metadata=metadata,
                        checks=checks,
                    )
                )
        if not jobs:
            QMessageBox.information(
                self,
                "No tissue to tile",
                f"None of the {columns * rows:,} tiles has {min_tissue:.0%} tissue on the overview.",
            )
            return
        if len(jobs) > 100:
            answer = QMessageBox.question(
                self,
                "Tile selection",
                f"Read {len(jobs):,} tiles of {side:,} × {side:,} source pixels "
                f"({skipped:,} more are glass on the overview) and save those that "
                f"pass the checks as {patch} × {patch} px patches in\n{directory}?",
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Yes,
            )
            if answer != QMessageBox.Yes:
                return

        self.batch_cancel = threading.Event()
        self._set_busy(True, tiling=True)
        self.crop_progress.setRange(0, len(jobs))
        self.crop_progress.setValue(0)
        worker = TileBatchWorker(
            jobs, directory / f"tiles_{batch}.csv", skipped, self.batch_cancel
        )
        worker.signals.progress.connect(self._tile_progress)
        worker.signals.finished.connect(self._tile_finished)
        self.crop_pool.start(worker)
        self.statusBar().showMessage(f"Tiling: reading {len(jobs):,} tiles…")

    @staticmethod
    def _count_text(counts: Dict[str, int]) -> str:
        parts = [f"{counts.get('saved', 0):,} saved"]
        for key, value in sorted(counts.items()):
            if key not in {"saved", "error"}:
                parts.append(f"{value:,} {key}")
        if counts.get("error"):
            parts.append(f"{counts['error']:,} failed")
        return ", ".join(parts)

    def _tile_progress(self, payload: dict) -> None:
        self.crop_progress.setRange(0, payload["total"])
        self.crop_progress.setValue(payload["done"])
        self.statusBar().showMessage(
            f"Tiling: {payload['done']:,} / {payload['total']:,} tiles read — "
            + self._count_text(payload["counts"])
        )

    def _tile_finished(self, payload: dict) -> None:
        self._set_busy(False)
        summary = (
            f"{'Tiling cancelled' if payload['cancelled'] else 'Tiling finished'}: "
            f"{payload['read']:,} of {payload['total']:,} tiles read — "
            + self._count_text(payload["counts"])
            + f". {payload['skipped_beforehand']:,} tiles were glass on the overview."
        )
        if payload["csv_error"]:
            summary += f"\n\nThe tile list could not be written: {payload['csv_error']}"
        else:
            summary += f"\n\nTile list: {payload['csv_path']}"
        if payload["errors"]:
            summary += "\n\nFirst errors:\n" + "\n".join(payload["errors"])
        self.export_status_label.setText(summary.split("\n\n")[0])
        self.export_status_label.show()
        self.statusBar().showMessage(summary.split("\n\n")[0])
        QMessageBox.information(self, "Tiling", summary)

    def _cancel_tiling(self) -> None:
        self.batch_cancel.set()
        self.cancel_tiles_button.setEnabled(False)
        self.statusBar().showMessage("Cancelling — finishing the tiles already being read…")

    def _find_sharpest_z(self) -> None:
        if self.descriptor is None or self.focus_busy:
            return
        if len(self.descriptor.z_planes()) < 2:
            return
        region = self.canvas.selected_pixel_region()
        if region is None:
            rect = self.visible_world_rect
            if rect is None:
                return
            x0 = max(0, int(math.floor(rect.left())))
            y0 = max(0, int(math.floor(rect.top())))
            x1 = min(self.descriptor.width, int(math.ceil(rect.right())))
            y1 = min(self.descriptor.height, int(math.ceil(rect.bottom())))
            if x1 <= x0 or y1 <= y0:
                return
            region = (x0, y0, x1 - x0, y1 - y0)
            if region[2] * region[3] > self.max_source_pixels:
                self.statusBar().showMessage(
                    "Zoom in or select an area first: the sharpest plane depends on the location"
                )
                return
        self.focus_busy = True
        self.auto_z_button.setEnabled(False)
        worker = FocusScanWorker(self.descriptor, self._current_selectors(), region)
        worker.signals.progress.connect(self._crop_progress_changed)
        worker.signals.finished.connect(self._focus_scan_finished)
        self.focus_pool.start(worker)

    def _focus_scan_finished(self, payload: dict) -> None:
        self.focus_busy = False
        if self.descriptor is None:
            return
        self.auto_z_button.setEnabled(len(self.descriptor.z_planes()) > 1)
        if (
            payload.get("path") != str(self.descriptor.path)
            or payload.get("scene") != self.descriptor.scene
        ):
            return
        if "error" in payload:
            self.statusBar().showMessage("Focus search failed: " + payload["error"])
            return
        best = int(payload["best_z"])
        scores = "  ".join(
            f"Z{z_index} {value:.2f}" for z_index, value in payload["scores"].items()
        )
        self.focus_label.setText(
            f"Sharpest plane here: Z {best}\nRelative sharpness: {scores}"
        )
        self.focus_label.show()
        if best != self.z_spin.value():
            self.z_spin.setValue(best)
        self.statusBar().showMessage(f"Showing the sharpest Z plane for this area: Z {best}")

    def _current_selectors(self) -> Dict[str, int]:
        if self.descriptor is None:
            return {}
        return self.descriptor.selectors(self.channel_spin.value(), self.z_spin.value())

    def _load_current_file(self, _index: int = 0) -> None:
        if not self.paths:
            return
        self.file_token += 1
        token = self.file_token
        self.overview_cancel.set()
        self.overview_cancel = threading.Event()
        self.detail_timer.stop()
        self.pending_detail = None
        self.canvas.clear_detail()
        self.canvas.clear_selection()
        self.sample_list.clear()
        self.sample_records.clear()
        self.progress.setValue(0)
        self.statusBar().showMessage("Reading image metadata…")
        QApplication.processEvents()

        path = self.paths[self.file_combo.currentIndex()]
        try:
            descriptor = ImageDescriptor.open(path, scene=self.scene)
        except Exception as exc:
            self.descriptor = None
            self._notify_spatial()
            QMessageBox.critical(self, "Cannot open image", f"{type(exc).__name__}: {exc}")
            self.statusBar().showMessage(f"Could not open {path.name}")
            return
        if token != self.file_token:
            return
        if descriptor.backend == "pillow" and path in self.pixel_size_entries:
            entered = self.pixel_size_entries[path]
            descriptor = dataclasses.replace(
                descriptor,
                pixel_size_um=entered,
                pixel_size_origin=PIXEL_SIZE_ORIGIN_GUI if entered else None,
            )
        self.descriptor = descriptor
        self.overview_rgb = None
        self.slide_background = None
        self.export_status_label.hide()

        self.channel_spin.blockSignals(True)
        c_start, c_end = descriptor.dimension_range("C")
        self.channel_spin.setRange(c_start, max(c_start, c_end - 1))
        self.channel_spin.setValue(min(max(self.initial_channel, c_start), max(c_start, c_end - 1)))
        self.channel_spin.setEnabled(c_end - c_start > 1)
        self.channel_spin.blockSignals(False)

        self.z_spin.blockSignals(True)
        z_start, z_end = descriptor.dimension_range("Z")
        z_last = max(z_start, z_end - 1)
        self.z_spin.setRange(z_start, z_last)
        if self.initial_z is None:
            # Zeiss scanners centre Z stacks on their autofocus plane.  The
            # sharpest plane is measured on tissue once the overview is ready.
            self.z_spin.setValue((z_start + z_last) // 2)
        else:
            self.z_spin.setValue(min(max(self.initial_z, z_start), z_last))
        self.z_spin.setEnabled(z_end - z_start > 1)
        self.z_spin.blockSignals(False)
        self.auto_z_pending = self.initial_z is None and z_end - z_start > 1
        self._update_export_controls()

        overview_width, overview_height = self._overview_dimensions(descriptor)
        self.current_overview = QImage(
            overview_width, overview_height, QImage.Format_RGB888
        )
        self.current_overview.fill(QColor(255, 255, 255))
        self.canvas.set_world(descriptor.width, descriptor.height, self.current_overview)

        self.info_text = self._compose_info_text(descriptor)
        self.info_label.setText(self.info_text)
        if descriptor.backend == "pillow":
            self._prepare_pillow_image()
        else:
            self.decode_label.hide()
        self._load_or_start_overview()
        self._notify_spatial()

    def _compose_info_text(self, descriptor: ImageDescriptor) -> str:
        dims = " ".join(
            f"{dim}={hi - lo}" for dim, (lo, hi) in sorted(descriptor.dimensions.items())
            if dim not in {"A", "B", "X", "Y"}
        )
        if descriptor.backend == "pillow":
            format_details = (
                f"{descriptor.file_format} · {descriptor.pixel_type} · "
                f"{descriptor.bits_per_sample}-bit\n"
                + (
                    f"converted to 8-bit RGB: {descriptor.mode_conversion}"
                    if descriptor.mode_conversion
                    else "RGB pixels kept as stored"
                )
            )
            warning = orientation_warning(descriptor)
            if warning:
                format_details += f"\n⚠ {warning}"
        else:
            format_details = (
                dims
                if descriptor.backend == "czi"
                else f"{descriptor.backend} pyramid: {len(descriptor.level_dimensions)} level(s)"
            )
        pixel_size = (
            f"{descriptor.pixel_size_um:.4f} µm/px"
            if descriptor.pixel_size_um
            else "no pixel size (uncalibrated)"
        )
        if descriptor.backend == "pillow" and descriptor.pixel_size_um:
            pixel_size += f" ({descriptor.pixel_size_origin})"
        return (
            f"{descriptor.path.name}\n"
            f"{human_bytes(descriptor.file_size)}\n"
            f"{descriptor.width:,} × {descriptor.height:,} px, {pixel_size}\n"
            f"origin ({descriptor.offset_x:,}, {descriptor.offset_y:,})\n"
            + (
                f"scene {descriptor.scene} of {descriptor.scene_count}\n"
                if descriptor.scene_count > 1
                else ""
            )
            + f"{format_details}"
        )

    def _show_info_text(self) -> None:
        text = self.info_text
        if self.slide_background is not None:
            red, green, blue = (int(round(value)) for value in self.slide_background)
            text += f"\nglass RGB ({red}, {green}, {blue})"
        self.info_label.setText(text)

    def _prepare_pillow_image(self) -> None:
        """Warn about an EXIF orientation, and have a large image decoded once."""

        descriptor = self.descriptor
        assert descriptor is not None
        warning = orientation_warning(descriptor)
        if warning and descriptor.path not in self.orientation_warned:
            self.orientation_warned.add(descriptor.path)
            box = QMessageBox(
                QMessageBox.Warning,
                "EXIF orientation not applied",
                f"{descriptor.path.name}: {warning}\n\nPatches and their coordinates "
                "JSON use the stored pixel grid, so detections map back to the file "
                "as stored. The orientation is recorded in every JSON.",
                QMessageBox.Ok,
                self,
            )
            box.setWindowModality(Qt.NonModal)
            box.show()
            self.orientation_box = box
            self.statusBar().showMessage(warning)
        if not descriptor.decode_cache:
            self.decode_label.hide()
            return
        cache = descriptor.decode_cache
        record = decode_cache_status(descriptor)
        if record is not None:
            self.decode_states[cache] = {"status": "ready", "record": record, "serial": None}
            self._report_decode_cache(cache, record, built=False)
        elif self.decode_states.get(cache, {}).get("status") != "running":
            self.decode_serial += 1
            self.decode_states[cache] = {"status": "queued", "serial": self.decode_serial}
            worker = DecodeCacheWorker(
                descriptor, self.decode_serial, self.overview_cancel, self.decode_abort
            )
            worker.signals.progress.connect(self._decode_progress)
            worker.signals.finished.connect(self._decode_finished)
            self.decode_pool.start(worker)
        self._show_decode_state()

    def _full_resolution_ready(self) -> bool:
        """False while a large PNG or JPEG has no decoded full-resolution pixels."""

        descriptor = self.descriptor
        if descriptor is None or descriptor.backend != "pillow" or not descriptor.decode_cache:
            return True
        return self.decode_states.get(descriptor.decode_cache, {}).get("status") == "ready"

    def _decode_wait_message(self) -> str:
        descriptor = self.descriptor
        if descriptor is None or not descriptor.decode_cache:
            return "No image is open"
        state = self.decode_states.get(descriptor.decode_cache, {})
        if state.get("status") == "failed":
            return (
                f"The full-resolution pixels of {descriptor.path.name} could not be "
                f"decoded: {state.get('error')}"
            )
        done = (
            f" ({state.get('fraction', 0.0):.0%} done)"
            if state.get("status") == "running"
            else ""
        )
        return (
            f"{descriptor.path.name} is being decoded once into the full-resolution "
            f"cache{done}. Detail views and patch exports start when it is ready."
        )

    def _show_decode_state(self) -> None:
        descriptor = self.descriptor
        if descriptor is None or descriptor.backend != "pillow" or not descriptor.decode_cache:
            self.decode_label.hide()
            return
        state = self.decode_states.get(descriptor.decode_cache, {})
        status = state.get("status")
        if status == "ready":
            text = (
                "Full resolution: decode cache ready, "
                f"{human_bytes(int(state['record']['tiff_bytes']))}\n{descriptor.decode_cache}"
            )
        elif status == "failed":
            text = f"Full resolution not available: {state.get('error')}"
        elif status == "running":
            text = (
                "Full resolution: decoding once into the cache… "
                f"{state.get('fraction', 0.0):.0%}"
            )
        else:
            text = "Full resolution: waiting to decode…"
        self.decode_label.setText(text)
        self.decode_label.show()

    def _report_decode_cache(self, cache: str, record: dict, built: bool) -> None:
        """Print where the decode cache is and its size, once per cache and session."""

        if cache in self.decode_reported:
            return
        self.decode_reported.add(cache)
        name = Path(record["source_path"]).name
        size = human_bytes(int(record["tiff_bytes"]))
        if built:
            print(
                f"{name}: decoded once in {record['build_seconds']:.0f} s into the "
                f"full-resolution cache {cache} ({size})",
                flush=True,
            )
        else:
            print(f"{name}: using the full-resolution cache {cache} ({size})", flush=True)

    def _decode_progress(self, payload: dict) -> None:
        state = self.decode_states.get(payload.get("cache"))
        if state is None or state.get("serial") != payload.get("serial"):
            return
        state["status"] = "running"
        state["fraction"] = float(payload.get("fraction", 0.0))
        if self.descriptor is not None and self.descriptor.decode_cache == payload.get("cache"):
            self._show_decode_state()

    def _decode_finished(self, payload: dict) -> None:
        cache = payload.get("cache")
        state = self.decode_states.get(cache)
        if state is None or state.get("serial") != payload.get("serial"):
            return
        if payload.get("skipped") or payload.get("cancelled"):
            self.decode_states.pop(cache, None)
            return
        current = self.descriptor is not None and self.descriptor.decode_cache == cache
        name = Path(payload["path"]).name
        if "error" in payload:
            self.decode_states[cache] = {
                "status": "failed",
                "error": payload["error"],
                "serial": payload.get("serial"),
            }
            print(f"{name}: full-resolution decoding failed: {payload['error']}", flush=True)
            if current:
                self._show_decode_state()
                self.statusBar().showMessage("Full-resolution decoding failed")
                QMessageBox.warning(
                    self,
                    "Full resolution not available",
                    f"{name} could not be decoded into the full-resolution cache:\n\n"
                    f"{payload['error']}\n\nThe overview still works; detail views and "
                    "patch exports need the decoded pixels.",
                )
            return
        record = payload["record"]
        self.decode_states[cache] = {
            "status": "ready",
            "record": record,
            "serial": payload.get("serial"),
        }
        self._report_decode_cache(cache, record, bool(payload.get("built")))
        if current:
            self.descriptor = dataclasses.replace(self.descriptor, decoder=record["decoder"])
            self._show_decode_state()
            self.statusBar().showMessage(
                f"Full resolution of {name} ready: zoom in for original pixels"
            )
            self._viewport_changed(QRectF(self.canvas.view_rect))

    def _overview_dimensions(self, descriptor: ImageDescriptor) -> Tuple[int, int]:
        scale = min(
            self.overview_limit.width() / descriptor.width,
            self.overview_limit.height() / descriptor.height,
            1.0,
        )
        return (
            max(1, int(round(descriptor.width * scale))),
            max(1, int(round(descriptor.height * scale))),
        )

    def _cache_key(self) -> Optional[str]:
        if self.cache_dir is None or self.descriptor is None:
            return None
        stat = self.descriptor.path.stat()
        material = "|".join(
            (
                str(CACHE_VERSION),
                str(self.descriptor.path),
                str(stat.st_size),
                str(stat.st_mtime_ns),
                str(self.scene),
                str(self.overview_channel),
                str(self.overview_z),
                str(self.sample_count),
                str(self.current_overview.width()),
                str(self.current_overview.height()),
            )
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]

    def _cache_paths(self) -> Optional[Tuple[Path, Path, Path]]:
        key = self._cache_key()
        if key is None or self.cache_dir is None:
            return None
        return (
            self.cache_dir / f"{key}-overview.jpg",
            self.cache_dir / f"{key}-atlas.png",
            self.cache_dir / f"{key}.json",
        )

    def _load_or_start_overview(self) -> None:
        if self.descriptor is None:
            return
        self.overview_channel = self.channel_spin.value()
        self.overview_z = self.z_spin.value()
        cache_paths = self._cache_paths()
        if cache_paths is not None:
            overview_path, atlas_path, metadata_path = cache_paths
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                overview = QImage(str(overview_path))
                if metadata.get("version") != CACHE_VERSION or overview.isNull():
                    raise ValueError("Invalid or incomplete overview cache")
                if metadata.get("mode") == "dense":
                    self.current_overview = overview
                    self.canvas.set_overview(self.current_overview)
                    self._add_whole_image_item()
                    self.progress.setRange(0, 1)
                    self.progress.setValue(1)
                    self.progress_label.setText("Cached complete overview ready")
                    self.statusBar().showMessage(
                        "Complete overview loaded from cache; zoom in for original pixels"
                    )
                    self._overview_ready()
                    return

                atlas = QImage(str(atlas_path))
                if not atlas.isNull():
                    self.current_overview = overview
                    self.canvas.set_overview(self.current_overview)
                    tile_width = int(metadata["tile_width"])
                    tile_height = int(metadata["tile_height"])
                    columns = int(metadata["columns"])
                    for position, record in enumerate(metadata["records"]):
                        row, column = divmod(position, columns)
                        image = atlas.copy(
                            column * tile_width,
                            row * tile_height,
                            tile_width,
                            tile_height,
                        )
                        self._add_sample_record(record, image, draw_on_overview=False)
                    self.progress.setRange(0, max(1, len(metadata["records"])))
                    self.progress.setValue(len(metadata["records"]))
                    self.progress_label.setText(
                        f"Cached sampled overview: {len(metadata['records'])} tiles"
                    )
                    self.statusBar().showMessage(
                        "Sampled overview loaded from cache; zoom in or choose a sample"
                    )
                    return
            except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
                pass

        self.progress.setRange(0, max(1, self.sample_count))
        self.progress_label.setText("Building complete overview…")
        worker = OverviewWorker(
            token=self.file_token,
            descriptor=self.descriptor,
            selectors=self.descriptor.tile_selectors(
                self.channel_spin.value(), self.z_spin.value()
            ),
            sample_count=self.sample_count,
            thumbnail_size=QSize(160, 120),
            overview_size=QSize(
                self.current_overview.width(), self.current_overview.height()
            ),
            cancel_event=self.overview_cancel,
        )
        worker.signals.sample.connect(self._overview_sample_ready)
        worker.signals.finished.connect(self._overview_finished)
        self.overview_pool.start(worker)
        self.statusBar().showMessage(
            "Building a complete low-resolution overview in the background…"
        )

    def _overview_sample_ready(self, payload: dict) -> None:
        if payload.get("token") != self.file_token:
            return
        self.progress.setRange(0, max(1, int(payload["total"])))
        self.progress.setValue(int(payload["done"]))
        if payload.get("error"):
            return
        if payload.get("overview_chunk"):
            target = QRect(*payload["target"])
            painter = QPainter(self.current_overview)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            painter.drawImage(target, payload["image"])
            painter.end()
            self.canvas.set_overview(self.current_overview)
            self.progress_label.setText(
                f"Building complete overview: {payload['done']} / {payload['total']}"
            )
            return
        if payload.get("full_overview"):
            self.current_overview = payload["image"]
            self.canvas.set_overview(self.current_overview)
            self.progress_label.setText("Overview loaded")
            return
        record = {
            "mosaic_index": int(payload["mosaic_index"]),
            "bbox": list(payload["bbox"]),
        }
        self._add_sample_record(record, payload["image"], draw_on_overview=True)
        self.progress_label.setText(
            f"Sampled overview: {payload['done']} / {payload['total']}"
        )

    def _add_sample_record(self, record: dict, image: QImage, draw_on_overview: bool) -> None:
        if self.descriptor is None:
            return
        x, y, width, height = (int(value) for value in record["bbox"])
        stored = {
            "mosaic_index": int(record["mosaic_index"]),
            "bbox": [x, y, width, height],
            "image": image,
        }
        self.sample_records.append(stored)

        if draw_on_overview:
            target = QRectF(
                (x - self.descriptor.offset_x)
                / self.descriptor.width
                * self.current_overview.width(),
                (y - self.descriptor.offset_y)
                / self.descriptor.height
                * self.current_overview.height(),
                width / self.descriptor.width * self.current_overview.width(),
                height / self.descriptor.height * self.current_overview.height(),
            )
            painter = QPainter(self.current_overview)
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            painter.drawImage(target, image)
            painter.setPen(QPen(QColor(80, 200, 255, 180), 1))
            painter.drawRect(target)
            painter.end()
            self.canvas.set_overview(self.current_overview)

        sample_name = (
            f"M {stored['mosaic_index']}"
            if self.descriptor.backend == "czi"
            else f"Sample {stored['mosaic_index'] + 1}"
        )
        item = QListWidgetItem(QIcon(QPixmap.fromImage(image)), sample_name)
        relative_bbox = (
            x - self.descriptor.offset_x,
            y - self.descriptor.offset_y,
            width,
            height,
        )
        item.setData(Qt.UserRole, relative_bbox)
        item.setToolTip(
            f"{sample_name}\nx={x:,}, y={y:,}\n{width:,} × {height:,} px"
        )
        self.sample_list.addItem(item)

    def _add_whole_image_item(self) -> None:
        if self.descriptor is None or self.current_overview.isNull():
            return
        self.sample_list.clear()
        thumbnail = self.current_overview.scaled(
            QSize(128, 96), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        item = QListWidgetItem(QIcon(QPixmap.fromImage(thumbnail)), "Whole image")
        item.setData(
            Qt.UserRole,
            (0, 0, self.descriptor.width, self.descriptor.height),
        )
        item.setToolTip("Complete low-resolution overview; double-click to fit")
        self.sample_list.addItem(item)

    def _overview_finished(self, payload: dict) -> None:
        if payload.get("token") != self.file_token or payload.get("cancelled"):
            return
        valid = int(payload.get("valid", 0))
        errors = int(payload.get("errors", 0))
        if payload.get("dense_overview"):
            self.progress_label.setText(
                "Overview ready"
                + (f" — {errors} region(s) unreadable" if errors else "")
            )
        else:
            self.progress_label.setText(
                f"Sampled overview complete: {valid} tiles"
                + (f", {errors} unreadable" if errors else "")
            )
        if valid:
            if payload.get("dense_overview"):
                self._add_whole_image_item()
            self._save_overview_cache()
            if payload.get("dense_overview"):
                self._overview_ready()
            message = (
                (
                    f"Overview ready with {errors} unreadable region(s); "
                    "zoom in for original pixels."
                    if errors
                    else "Overview ready. Zoom in for original pixels."
                )
                if payload.get("dense_overview")
                else "Overview ready. Double-click a sample or zoom in for a detailed render."
            )
            self.statusBar().showMessage(message)
        else:
            examples = "\n".join(payload.get("error_examples", []))
            self.statusBar().showMessage("No overview regions could be read")
            QMessageBox.warning(
                self,
                "Whole-image overview failed",
                "No overview regions could be read. The file may be incomplete or damaged.\n\n"
                + examples,
            )

    def _overview_ready(self) -> None:
        """Measure the glass colour; for Z stacks, look for the sharpest plane."""

        if self.descriptor is None or self.current_overview.isNull():
            return
        overview = self.current_overview
        if max(overview.width(), overview.height()) > 4096:
            overview = overview.scaled(
                QSize(4096, 4096), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
        self.overview_rgb = qimage_to_rgb(overview)
        self.slide_background = estimate_background_rgb(self.overview_rgb)
        if self.slide_background is not None:
            red, green, blue = (int(round(value)) for value in self.slide_background)
            self.info_label.setText(f"{self.info_text}\nglass RGB ({red}, {green}, {blue})")
        if self.auto_z_pending:
            self.auto_z_pending = False
            self._start_focus_survey()

    def _focus_cache_path(self) -> Optional[Path]:
        if self.cache_dir is None or self.descriptor is None:
            return None
        stat = self.descriptor.path.stat()
        material = "|".join(
            (
                "focus-survey-1",
                str(self.descriptor.path),
                str(stat.st_size),
                str(stat.st_mtime_ns),
                str(self.scene),
                str(self.channel_spin.value()),
            )
        )
        return self.cache_dir / (
            hashlib.sha256(material.encode("utf-8")).hexdigest()[:24] + "-focus.json"
        )

    def _start_focus_survey(self) -> None:
        """Find the plane that is sharpest over the tissue and show it."""

        if self.descriptor is None or len(self.descriptor.z_planes()) < 2:
            return
        self.survey_start_z = self.z_spin.value()
        cache_path = self._focus_cache_path()
        if cache_path is not None:
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                cached["median_relative"] = {
                    int(z_index): value for z_index, value in cached["median_relative"].items()
                }
                cached["token"] = self.file_token
                self._focus_survey_finished(cached, from_cache=True)
                return
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if self.slide_background is None or self.overview_rgb is None:
            return
        regions = tissue_windows(
            self.overview_rgb,
            self.slide_background,
            (self.descriptor.width, self.descriptor.height),
            size=1024,
            count=8,
        )
        if not regions:
            return
        self.focus_label.setText(
            f"Finding the sharpest Z plane on {len(regions)} tissue areas…"
        )
        self.focus_label.show()
        worker = FocusSurveyWorker(
            self.file_token, self.descriptor, self._current_selectors(), regions
        )
        worker.signals.finished.connect(self._focus_survey_finished)
        self.focus_pool.start(worker)

    def _focus_survey_finished(self, payload: dict, from_cache: bool = False) -> None:
        if payload.get("token") != self.file_token or self.descriptor is None:
            return
        if "error" in payload:
            self.focus_label.setText("Sharpest-plane search failed: " + payload["error"])
            return
        if not from_cache:
            cache_path = self._focus_cache_path()
            if cache_path is not None:
                try:
                    self.cache_dir.mkdir(parents=True, exist_ok=True)
                    record = {key: payload[key] for key in ("best_z", "median_relative", "areas")}
                    cache_path.write_text(json.dumps(record), encoding="utf-8")
                except OSError:
                    pass
        best = int(payload["best_z"])
        scores = "  ".join(
            f"Z{z_index} {value:.2f}" for z_index, value in payload["median_relative"].items()
        )
        self.focus_label.setText(
            f"Sharpest plane over {payload['areas']} tissue areas: Z {best}\n"
            f"Median relative sharpness: {scores}"
        )
        self.focus_label.show()
        # Respect a plane the user picked while the search was running.
        if self.z_spin.value() == self.survey_start_z and best != self.z_spin.value():
            self.z_spin.setValue(best)
            self.statusBar().showMessage(f"Showing Z {best}, the sharpest plane over the tissue")

    def _save_overview_cache(self) -> None:
        cache_paths = self._cache_paths()
        if cache_paths is None:
            return
        overview_path, atlas_path, metadata_path = cache_paths
        try:
            assert self.cache_dir is not None
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            if not self.sample_records:
                if not self.current_overview.save(str(overview_path), "JPEG", 92):
                    return
                metadata = {
                    "version": CACHE_VERSION,
                    "mode": "dense",
                    "width": self.current_overview.width(),
                    "height": self.current_overview.height(),
                }
                metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
                return

            tile_width, tile_height = 160, 120
            columns = min(8, len(self.sample_records))
            rows = math.ceil(len(self.sample_records) / columns)
            atlas = QImage(
                columns * tile_width,
                rows * tile_height,
                QImage.Format_RGB888,
            )
            atlas.fill(QColor(20, 20, 20))
            painter = QPainter(atlas)
            for position, record in enumerate(self.sample_records):
                row, column = divmod(position, columns)
                painter.drawImage(
                    QRect(column * tile_width, row * tile_height, tile_width, tile_height),
                    record["image"],
                )
            painter.end()

            if not self.current_overview.save(str(overview_path), "JPEG", 92):
                return
            if not atlas.save(str(atlas_path), "PNG"):
                return
            metadata = {
                "version": CACHE_VERSION,
                "mode": "sampled",
                "tile_width": tile_width,
                "tile_height": tile_height,
                "columns": columns,
                "records": [
                    {
                        "mosaic_index": record["mosaic_index"],
                        "bbox": record["bbox"],
                    }
                    for record in self.sample_records
                ],
            }
            metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        except OSError:
            # A read-only home/cache should never prevent viewing the image.
            return

    def _dimension_changed(self, _value: int) -> None:
        if self.descriptor is None:
            return
        if self.channel_spin.value() == self.overview_channel:
            # Z planes differ only in fine focus, which the overview cannot
            # show, so it is kept and only the detailed view is read again.
            self.view_serial += 1
            self._viewport_changed(QRectF(self.canvas.view_rect))
            self._selection_changed(self.canvas.selected_pixel_region())
            return
        self.file_token += 1
        self.overview_cancel.set()
        self.overview_cancel = threading.Event()
        self.detail_timer.stop()
        self.pending_detail = None
        self.canvas.clear_detail()
        self.sample_list.clear()
        self.sample_records.clear()
        self.current_overview.fill(QColor(255, 255, 255))
        self.canvas.set_overview(self.current_overview)
        self._load_or_start_overview()

    def _viewport_changed(self, rect: QRectF) -> None:
        if self.descriptor is None:
            return
        self.visible_world_rect = QRectF(rect)
        self.view_serial += 1
        self.pending_detail = (self.view_serial, QRectF(rect))
        self.detail_timer.start()

    def _request_visible_detail(self) -> None:
        if self.descriptor is None or self.pending_detail is None:
            return
        serial, rect = self.pending_detail
        source_pixels = rect.width() * rect.height()
        if source_pixels > self.max_source_pixels:
            self.pending_detail = None
            required_zoom = math.sqrt(source_pixels / self.max_source_pixels)
            self.statusBar().showMessage(
                f"Whole-image overview active — zoom in about {required_zoom:.1f}× more "
                "to load detailed pixels"
            )
            return
        if not self._full_resolution_ready():
            # The request stays pending; _decode_finished() renders it later.
            self.statusBar().showMessage(self._decode_wait_message())
            return
        if self.detail_busy:
            return

        x0 = max(0, int(math.floor(rect.left())))
        y0 = max(0, int(math.floor(rect.top())))
        x1 = min(self.descriptor.width, int(math.ceil(rect.right())))
        y1 = min(self.descriptor.height, int(math.ceil(rect.bottom())))
        width, height = max(1, x1 - x0), max(1, y1 - y0)
        self.pending_detail = None
        self.detail_busy = True
        worker = DetailWorker(
            token=self.file_token,
            view_serial=serial,
            descriptor=self.descriptor,
            selectors=self._current_selectors(),
            relative_region=(x0, y0, width, height),
            target_size=QSize(max(1, self.canvas.width()), max(1, self.canvas.height())),
        )
        worker.signals.finished.connect(self._detail_finished)
        self.detail_pool.start(worker)
        self.statusBar().showMessage(
            f"Reading visible region ({width:,} × {height:,} source pixels)…"
        )

    def _detail_finished(self, payload: dict) -> None:
        self.detail_busy = False
        if payload.get("token") == self.file_token:
            if "error" in payload:
                self.statusBar().showMessage(
                    "Visible region could not be read: " + payload["error"]
                )
            elif payload.get("view_serial") == self.view_serial:
                self.canvas.set_detail(payload["image"], payload["region"])
                scale = float(payload.get("scale", 1.0))
                self.statusBar().showMessage(
                    f"Detailed region ready (rendered at {scale * 100:.1f}% of source resolution)"
                )
        if self.pending_detail is not None:
            QTimer.singleShot(0, self._request_visible_detail)

    def _cursor_moved(self, position: Tuple[float, float]) -> None:
        if self.descriptor is None:
            return
        relative_x, relative_y = position
        absolute_x = int(relative_x) + self.descriptor.offset_x
        absolute_y = int(relative_y) + self.descriptor.offset_y
        coordinate_text = f"Cursor  x {int(relative_x):,}  y {int(relative_y):,}"
        if self.descriptor.offset_x or self.descriptor.offset_y:
            coordinate_text += f"  •  mosaic {absolute_x:,}, {absolute_y:,}"
        self.cursor_label.setText(coordinate_text)
        if self._spatial_tab_active():
            self.st_panel.cursor_moved(position)

    def _focus_sample_item(self, item: QListWidgetItem) -> None:
        data = item.data(Qt.UserRole)
        if data:
            self.canvas.focus_region(QRectF(*data), margin=4.0)

    def _focus_selected_sample(self) -> None:
        item = self.sample_list.currentItem()
        if item is None and self.sample_list.count():
            item = self.sample_list.item(0)
        if item is not None:
            self._focus_sample_item(item)

    def _previous_file(self) -> None:
        if self.paths:
            self.file_combo.setCurrentIndex((self.file_combo.currentIndex() - 1) % len(self.paths))

    def _next_file(self) -> None:
        if self.paths:
            self.file_combo.setCurrentIndex((self.file_combo.currentIndex() + 1) % len(self.paths))

    def _open_file_dialog(self) -> None:
        start = str(self.paths[self.file_combo.currentIndex()].parent) if self.paths else os.getcwd()
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Open large image",
            start,
            "Large images (*.czi *.tif *.tiff *.svs *.png *.jpg *.jpeg);;Zeiss CZI (*.czi);;"
            "Whole-slide TIFF/SVS (*.tif *.tiff *.svs);;PNG/JPEG (*.png *.jpg *.jpeg)",
        )
        if not path:
            return
        resolved = Path(path).resolve()
        if resolved in self.paths:
            self.file_combo.setCurrentIndex(self.paths.index(resolved))
            return
        self.paths.append(resolved)
        self.file_combo.addItem(resolved.name)
        self.file_combo.setCurrentIndex(len(self.paths) - 1)

    def closeEvent(self, event) -> None:
        if self.crop_busy:
            if self.tiling:
                answer = QMessageBox.question(
                    self,
                    "Tiling in progress",
                    "Stop tiling? Patches saved so far are kept, and the tile list "
                    "is written when the tiles being read are finished.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if answer == QMessageBox.Yes:
                    self._cancel_tiling()
            else:
                QMessageBox.information(
                    self,
                    "Patch export in progress",
                    "Please wait for the current original-resolution patch to finish saving.",
                )
            event.ignore()
            return
        if self.st_panel is not None:
            # Stops a running Visium analysis; its temporary folder is removed.
            self.st_panel.shutdown()
        self.overview_cancel.set()
        # Stops a decode-cache build at its next band; nothing half-written stays.
        self.decode_abort.set()
        discard_process_pool()
        event.accept()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape and self._spatial_tab_active():
            self.st_panel.clear_spot_selection()
            event.accept()
            return
        if event.key() == Qt.Key_Escape:
            self.canvas.clear_selection()
            if self.crop_mode_button.isChecked():
                self.crop_mode_button.setChecked(False)
            event.accept()
            return
        super().keyPressEvent(event)


def print_info(paths: Iterable[Path], scene: int) -> int:
    had_error = False
    for path in paths:
        try:
            descriptor = ImageDescriptor.open(path, scene=scene)
            dimensions = " ".join(
                f"{dim}={hi - lo}"
                for dim, (lo, hi) in sorted(descriptor.dimensions.items())
            )
            print(path)
            print(f"  file size: {human_bytes(descriptor.file_size)}")
            print(
                f"  image: {descriptor.width:,} x {descriptor.height:,} px "
                f"at ({descriptor.offset_x:,}, {descriptor.offset_y:,})"
            )
            print(f"  backend: {descriptor.backend}")
            print(f"  pixel type: {descriptor.pixel_type}")
            if descriptor.pixel_size_um:
                print(f"  pixel size: {descriptor.pixel_size_um:.4f} µm")
            if descriptor.scene_count > 1:
                print(f"  scene: {descriptor.scene} of {descriptor.scene_count}")
            if descriptor.backend == "czi":
                print(f"  dimensions: {dimensions}")
            elif descriptor.backend == "pillow":
                for line in pillow_info_lines(descriptor):
                    print(f"  {line}")
            else:
                levels = ", ".join(
                    f"{width}x{height}"
                    for width, height in descriptor.level_dimensions
                )
                print(f"  pyramid levels: {levels}")
        except Exception as exc:
            had_error = True
            print(f"{path}\n  ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1 if had_error else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Responsive lazy viewer for large CZI, TIFF, SVS, PNG, and JPEG images"
    )
    parser.add_argument(
        "path",
        type=Path,
        help="A .czi/.tif/.tiff/.svs/.png/.jpg/.jpeg file or a directory containing "
        "supported images",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=64,
        help="Number of progressive CZI overview chunks (default: 64)",
    )
    parser.add_argument(
        "--overview-max-dim",
        type=int,
        default=8192,
        help="Longest side of the cached whole-image overview (default: 8192)",
    )
    parser.add_argument(
        "--max-source-megapixels",
        type=float,
        default=40.0,
        help="Largest source region read for one detailed viewport (default: 40 MP)",
    )
    parser.add_argument("--channel", type=int, default=0, help="Initial channel index")
    parser.add_argument(
        "--z",
        type=int,
        default=None,
        help="Initial Z-plane index (default: the plane that is sharpest over the "
        "tissue, found once the overview is ready)",
    )
    parser.add_argument("--scene", type=int, default=0, help="CZI scene index (default: 0)")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Folder for saved patches, with one subfolder per image "
        "(default: asked on the first save)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help="Worker processes for decoding Z planes and saving tiles "
        f"(default: {DEFAULT_WORKERS}; 1 = no extra processes)",
    )
    parser.add_argument(
        "--pixel-size-um",
        type=float,
        default=None,
        help="Pixel size in µm for images without calibration, such as camera "
        "snapshots and every PNG or JPEG; enables µm/px scaling for them",
    )
    parser.add_argument(
        "--info",
        action="store_true",
        help="Print image metadata and exit without starting the GUI",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Do not read or write whole-image overview cache files",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path.home() / ".cache" / "gene_st_large_czi_viewer",
        help="Whole-image overview cache directory",
    )
    parser.add_argument(
        "--decode-cache-dir",
        type=Path,
        default=default_decode_cache_dir(),
        help="Folder for the decode cache of PNG and JPEG images over "
        f"{WHOLE_IMAGE_MAX_PIXELS // 1_000_000} megapixels: each is decoded once into "
        "a lossless tiled TIFF there (about a quarter of its decoded size), reused "
        "while the file's size and modification time are unchanged "
        f"(default: {default_decode_cache_dir()}). Must not be inside an image folder.",
    )
    parser.add_argument(
        "--st-cache-dir",
        type=Path,
        default=default_st_cache_dir(),
        help="Spatial transcriptomics tab: folder of the Visium analysis caches, one "
        "subfolder per Space Ranger sample, reused while the sample's files are unchanged "
        f"(default: {default_st_cache_dir()}). Must be outside the data folders.",
    )
    parser.add_argument(
        "--scanpy-python",
        type=Path,
        default=DEFAULT_SCANPY_PYTHON,
        help="Python of the environment with scanpy that runs gene_st_visium_prep.py "
        f"for the Spatial transcriptomics tab (default: {DEFAULT_SCANPY_PYTHON})",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be at least 1")
    if args.overview_max_dim < 512:
        parser.error("--overview-max-dim must be at least 512")
    if args.max_source_megapixels <= 0:
        parser.error("--max-source-megapixels must be greater than 0")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.pixel_size_um is not None and args.pixel_size_um <= 0:
        parser.error("--pixel-size-um must be greater than 0")

    global WORKER_COUNT, PIXEL_SIZE_OVERRIDE_UM, DECODE_CACHE_DIR
    global ST_CACHE_DIR, SCANPY_PYTHON
    WORKER_COUNT = args.workers
    PIXEL_SIZE_OVERRIDE_UM = args.pixel_size_um
    DECODE_CACHE_DIR = args.decode_cache_dir.expanduser().resolve()
    # Checked when an analysis is computed: never inside the image or sample folders.
    ST_CACHE_DIR = args.st_cache_dir.expanduser().resolve()
    SCANPY_PYTHON = args.scanpy_python.expanduser()

    try:
        paths = discover_image_files(args.path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    # The decode cache must never be written into a folder of source images.
    cache_text = str(DECODE_CACHE_DIR).lower().rstrip(os.sep) + os.sep
    for image_path in paths:
        if image_path.suffix.lower() in PILLOW_SUFFIXES:
            folder = str(image_path.parent).lower().rstrip(os.sep) + os.sep
            if cache_text.startswith(folder):
                parser.error(
                    f"--decode-cache-dir {DECODE_CACHE_DIR} is inside the image folder "
                    f"{image_path.parent}; choose a folder outside the data"
                )

    if args.info:
        return print_info(paths, scene=args.scene)

    app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    app.setApplicationName("GeneST Large Image Viewer")
    cache_dir = None if args.no_cache else args.cache_dir.expanduser().resolve()
    output_dir = None if args.output_dir is None else args.output_dir.expanduser().resolve()
    window = LargeImageViewer(
        paths=paths,
        sample_count=args.samples,
        overview_limit=QSize(args.overview_max_dim, args.overview_max_dim),
        max_source_megapixels=args.max_source_megapixels,
        initial_channel=args.channel,
        initial_z=args.z,
        scene=args.scene,
        cache_dir=cache_dir,
        output_dir=output_dir,
    )
    window.show()
    try:
        return int(app.exec_())
    finally:
        discard_process_pool()


if __name__ == "__main__":
    raise SystemExit(main())
