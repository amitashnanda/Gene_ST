"""The old Reinhard is reproduced exactly.  python src/models/dino_yolo_sam/tests/test_reinhard_old.py   (env spatial)"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
import reinhard_old as R  # noqa: E402
from common import load_config  # noqa: E402

CFG = load_config()
REF = CFG["paths"]["reference"]
OLD_TILES = Path(CFG["paths"]["root"]) / "dataset/reference_tiles/A1_Patches_nm"
RAW_TILES = Path(CFG["paths"]["root"]) / "dataset/inference_dataset/small_intestine/old_patches/old_patches_A1"


def _image(seed=0, h=120, w=160):
    rng = np.random.default_rng(seed)
    img = rng.integers(60, 200, (h, w, 3)).astype(np.uint8)
    img[:30] = (235, 238, 240)
    return img


def test_same_calls_as_the_old_script():
    """reinhard_old.normalize == the three lines of the first version."""
    import histomicstk as htk
    ref = cv2.imread(REF)
    mean_ref, std_ref = htk.preprocessing.color_conversion.lab_mean_std(ref)
    img = _image()
    old = htk.preprocessing.color_normalization.reinhard(img, mean_ref, std_ref)
    mu, sd = R.reference_stats(REF)
    assert np.allclose(mu, mean_ref) and np.allclose(sd, std_ref)
    new = R.normalize(img, mu, sd)
    assert new.dtype == np.uint8 and (new == old).all()


def test_old_normalized_visium_tiles_byte_identical():
    """The first version's own outputs (skipped when the old tiles are not on disk)."""
    from genest.io import load_rgb
    tiles = sorted(OLD_TILES.glob("patch_*.png"))[:3] if OLD_TILES.is_dir() else []
    if not tiles:
        print("   (old tiles not found: skipped)")
        return
    mu, sd = R.reference_stats(REF)
    for f in tiles:
        raw = np.ascontiguousarray(load_rgb(RAW_TILES / f.name)[..., ::-1])
        assert (cv2.imread(str(f)) == R.normalize(raw, mu, sd)).all(), f.name


def test_whole_image_statistics_reach_the_reference():
    """Without clipping, the normalized image has the reference's statistics (whole image, glass included)."""
    mu, sd = R.reference_stats(REF)
    out = R.normalize(_image(1), mu, sd)
    omu, osd = R.lab_stats(out)
    assert np.abs(omu - mu).max() < 0.05 and np.abs(osd - sd).max() < 0.05, (omu, mu, osd, sd)


def test_channel_order_matters_and_bgr_is_the_default():
    mu, sd = R.reference_stats(REF)
    mu_rgb, sd_rgb = R.reference_stats(REF, order="rgb")
    assert not np.allclose(mu, mu_rgb), "the reference statistics depend on the channel order"
    img = _image(2)
    a, b = R.normalize(img, mu, sd), R.normalize(img, mu_rgb, sd_rgb, order="rgb")
    assert a.shape == b.shape and (a != b).any()
    assert (R.normalize(img, mu, sd, order="bgr") == a).all()


def test_rejects_wrong_input():
    mu, sd = R.reference_stats(REF)
    for bad in (np.zeros((10, 10), np.uint8), np.zeros((10, 10, 3), np.float32), np.zeros((10, 10, 4), np.uint8)):
        try:
            R.normalize(bad, mu, sd)
        except ValueError:
            continue
        raise AssertionError("accepted a wrong input")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)}/{len(tests)} tests passed")
