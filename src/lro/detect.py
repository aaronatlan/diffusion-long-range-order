"""Find the blob centres in an image (real or generated), with sub-pixel accuracy.

Three steps:

1. Smoothing. Convolve with a small Gaussian (std ``smooth`` px). This averages out pixel noise
   (generated samples are never perfectly clean) and keeps blobs Gaussian: a Gaussian of std
   sigma convolved with one of std s is a Gaussian of std sqrt(sigma^2 + s^2).
2. Local maxima. A pixel is a candidate if it equals the maximum of its 3x3 neighbourhood (a
   max filter, i.e. max pooling with stride 1, 6.7960 lec 4) and is brighter than ``threshold``.
   Real blobs have a peak of 1 and the background is 0, so 0.5 is halfway; it rejects noise
   bumps and faint artefacts.
3. Sub-pixel refinement. For a Gaussian blob the logarithm of the intensity is a parabola:
   log I(x) = c - (x - x0)^2 / (2 s^2). Fitting a parabola through the log-values at the maximum
   and its two neighbours gives x0 exactly, separately in x and y:
       x0 = x_max + (log I[-1] - log I[+1]) / (2 (log I[-1] - 2 log I[0] + log I[+1])).
   The offset is clamped to [-0.5, 0.5]: if the fit wants to move further, the blob is
   malformed and we keep the pixel centre.

Coordinates are returned in pixels, (x, y) with the convention of ``render.py`` (pixel (row y,
column x) has its centre at (x + 0.5, y + 0.5)).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


@dataclass
class Detection:
    points: np.ndarray   # (n, 2) sub-pixel centres, px, (x, y)
    heights: np.ndarray  # (n,) peak value of the smoothed image (about 1 for a clean blob)


def detect(img01: np.ndarray, smooth: float = 0.8, threshold: float = 0.5) -> Detection:
    """Blob centres of an image in [0, 1] (indexed [y, x])."""
    s = gaussian_filter(img01.astype(np.float64), smooth, mode="constant")
    # a smoothed clean blob has a lower peak (sigma^2 / (sigma^2 + smooth^2) for sigma = 1 px);
    # rescale so that the threshold keeps its meaning (fraction of a clean peak)
    s = s * (1.0 + smooth ** 2)
    is_max = (s == maximum_filter(s, size=3, mode="constant")) & (s > threshold)
    # sub-pixel fit needs the two neighbours on each axis: drop the outermost pixels
    is_max[0, :] = is_max[-1, :] = is_max[:, 0] = is_max[:, -1] = False
    ys, xs = np.nonzero(is_max)
    logs = np.log(np.maximum(s, 1e-12))
    dx = _parabola_offset(logs[ys, xs - 1], logs[ys, xs], logs[ys, xs + 1])
    dy = _parabola_offset(logs[ys - 1, xs], logs[ys, xs], logs[ys + 1, xs])
    pts = np.stack([xs + 0.5 + dx, ys + 0.5 + dy], axis=1)
    return Detection(points=pts, heights=s[ys, xs])


def _parabola_offset(left: np.ndarray, centre: np.ndarray, right: np.ndarray) -> np.ndarray:
    curvature = left - 2.0 * centre + right
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(curvature < 0, (left - right) / (2.0 * curvature), 0.0)
    return np.clip(off, -0.5, 0.5)


def match(true_pts: np.ndarray, found_pts: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Pair true and detected points closer than ``tol`` (one-to-one, nearest first).

    Returns (indices into true_pts, indices into found_pts) of the matched pairs.
    """
    from scipy.spatial import cKDTree

    if len(true_pts) == 0 or len(found_pts) == 0:
        return np.array([], int), np.array([], int)
    d, j = cKDTree(found_pts).query(true_pts, distance_upper_bound=tol)
    order = np.argsort(d)
    used_t, used_f = set(), set()
    ti, fi = [], []
    for i in order:
        if not np.isfinite(d[i]):
            break
        if i in used_t or j[i] in used_f:
            continue
        used_t.add(i); used_f.add(j[i])
        ti.append(i); fi.append(j[i])
    return np.array(ti, int), np.array(fi, int)
