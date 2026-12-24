"""Content-based near-duplicate check with ORB, mirror-aware.

Two images "overlap" when >= 40 RANSAC inliers support one similarity transform (in our images
pairs fall into < 10 or >= 40 inliers with a clear gap)."""
import cv2
import numpy as np

OVERLAP_INLIERS = 40


def gray(rgb, max_side=1400):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    s = max_side / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


def orb_feats(g, n=1500):
    k, d = cv2.ORB_create(nfeatures=n).detectAndCompute(g, None)
    return (np.float32([x.pt for x in k]) if k else np.zeros((0, 2), np.float32)), d


def orb_inliers(a, b, ratio=0.75, thresh=4.0):
    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(da) < 20 or len(db) < 20:
        return 0
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m for m, n in (x for x in pairs if len(x) == 2) if m.distance < ratio * n.distance]
    if len(good) < 15:
        return 0
    _, inl = cv2.estimateAffinePartial2D(ka[[m.queryIdx for m in good]], kb[[m.trainIdx for m in good]],
                                         method=cv2.RANSAC, ransacReprojThreshold=thresh)
    return int(inl.sum()) if inl is not None else 0


def features(rgb):
    g = gray(rgb)
    return {"plain": orb_feats(g), "mirror": orb_feats(cv2.flip(g, 1))}


def overlap_inliers(fa, fb):
    """Max inliers of a vs b and of a vs mirrored b."""
    return max(orb_inliers(fa["plain"], fb["plain"]), orb_inliers(fa["plain"], fb["mirror"]))
