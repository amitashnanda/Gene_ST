"""The first version's Reinhard colour normalization, reproduced call for call with the HistomicsTK package.

First version (Gene_ST_v0/src/preprocessing/color_normalization.py:16-27; the same calls in preprocess_train.py:82-87,147):

    img = cv2.imread(reference)
    mean_ref, std_ref = htk.preprocessing.color_conversion.lab_mean_std(img)
    img_input = cv2.imread(image)
    im_nmzd = htk.preprocessing.color_normalization.reinhard(img_input, mean_ref, std_ref)
    cv2.imwrite(png, im_nmzd)

What that does (kept on purpose: this package reproduces the old normalization):
* statistics over the WHOLE image, glass included (no tissue mask), for the reference and for every image;
* the arrays are in OpenCV's B, G, R order, although HistomicsTK's functions are written for R, G, B. The same order
  is used for the reference and for the image, so the result is a consistent colour transfer, but in a different
  decorrelated space than the textbook one (measured: up to 19 grey levels apart on a camera photo);
* at the image's original resolution, before any resizing;
* HistomicsTK clips to [0, 255] and truncates to uint8.
"""
import cv2
import numpy as np


def _htk():
    from histomicstk.preprocessing import color_conversion, color_normalization   # env spatial (HistomicsTK 1.4.0)
    return color_conversion, color_normalization


def reference_stats(reference_path, order="bgr"):
    """(mu, sd) of the reference image computed them (cv2.imread -> lab_mean_std)."""
    ref = cv2.imread(str(reference_path))
    if ref is None:
        raise FileNotFoundError(reference_path)
    if order == "rgb":
        ref = np.ascontiguousarray(ref[..., ::-1])
    cc, _ = _htk()
    mu, sd = cc.lab_mean_std(ref)
    return np.asarray(mu, dtype=np.float64), np.asarray(sd, dtype=np.float64)


def normalize(bgr, mu, sd, order="bgr"):
    """bgr: uint8 (H, W, 3) in OpenCV order (cv2.imread, or genest.io.load_rgb(...)[..., ::-1], which is identical).
    Returns the normalized image in the same B, G, R order (ready for cv2.imwrite)."""
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"expected uint8 (H, W, 3), got {bgr.dtype} {bgr.shape}")
    _, cn = _htk()
    if order == "bgr":                                   # the old behaviour
        return cn.reinhard(np.ascontiguousarray(bgr), mu, sd)
    if order == "rgb":                                   # textbook channel order (not the old images)
        out = cn.reinhard(np.ascontiguousarray(bgr[..., ::-1]), mu, sd)
        return np.ascontiguousarray(out[..., ::-1])
    raise ValueError(order)


def lab_stats(bgr, order="bgr"):
    """Whole-image (mu, sd) in HistomicsTK's LAB, in the given channel order (QA and provenance)."""
    cc, _ = _htk()
    mu, sd = cc.lab_mean_std(np.ascontiguousarray(bgr if order == "bgr" else bgr[..., ::-1]))
    return np.asarray(mu, dtype=np.float64), np.asarray(sd, dtype=np.float64)
