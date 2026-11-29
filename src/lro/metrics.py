"""Coherence length xi of a set of images, from windowed Bragg coherence of their points.

Idea
----
For points r_j in a square window of side L, with a smooth taper w_j (Hann window, 1 at the
centre, 0 on the edges), the Bragg coherence is

    C_W = max_{k in A} | sum_j w_j exp(2 i pi k . r_j) | / sum_j w_j ,

the height of the strongest Fourier peak in the band A = {(1 - band) k0 <= |k| <= (1 + band) k0}
around the family's strongest Bragg peak k0. C_W = 1 when every point of the window is in phase
with one plane wave (perfect order across the window). If the window contains several domains
with unrelated phases, their contributions partly cancel and C_W drops. Maximizing over the whole
band (all directions) makes C_W independent of the orientation, and it works for quasicrystals,
whose Bragg peaks are as sharp as those of crystals.

Taking the maximum over k is done in two stages: a polar grid fine enough not to miss a peak
(steps of a quarter of the peak width 1/L), then Newton refinement of the best grid point
(``fourier.refine_peak``, from the student's research code).

Coherence profile and coherence length
--------------------------------------
For an ensemble of images (all samples of one model, or one calibration set), C(L) is the mean
of C_W over all windows of side L (tiled with stride L/2) of all images. It is compared with two
references of the same family and size, computed the same way:
    C_perf(L): perfect patterns;  C_RSA(L): random sequential adsorption (same density, same
    local exclusion, no order). For small windows C_RSA is not 0: a few random points can be
    nearly in phase by chance. That is why we normalize:
        r(L) = (C(L) - C_RSA(L)) / (C_perf(L) - C_RSA(L))     (1 = as ordered as a crystal,
                                                                 0 = as disordered as RSA)
Only window sizes where the two references are clearly different (C_perf - C_RSA >= 0.2) are
used: in small windows (a handful of points) even random points look coherent, the denominator is
tiny and r becomes hypersensitive to small position errors. This sets the lower end of the
measurable range (about 4a).
xi is the window size where r(L) falls below 1/2 (log-linear interpolation between window
sizes). If r never falls below 1/2, the ensemble is coherent over the whole image and xi is
censored from above ("xi >= L_max"); if r is already below 1/2 at the smallest usable window, xi
is censored from below ("xi <= L_min"). Confidence intervals come from a bootstrap over images
(the image is the independent unit, not the window).
The references must go through the same pipeline as the ensemble they normalize (images, then
detection), so that detection effects cancel.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import fourier
from .config import geometry
from .detect import detect
from .patterns import FIB_MEAN, TAU
from .patterns import sample as sample_points

# Radius of the strongest Bragg peak of each family, in cycles per a (on the point set).
#   TF, TR: first ring of the triangular lattice, 2 / sqrt(3).
#   FIB: strongest peak of a Fibonacci chain, TAU / (mean spacing).
#   PEN: strongest ring of the Penrose vertex set with edge PEN_EDGE (measured: 1.93 / a).
K0_PER_A = {"TF": 2.0 / 3.0 ** 0.5, "TR": 2.0 / 3.0 ** 0.5, "FIB": TAU / FIB_MEAN, "PEN": 1.93,
            "PENR": 1.93}       # rotation does not move the radius (the search is on a ring)
BAND = 0.15
HALF = 0.5          # coherence threshold that defines xi
HIGH = 0.8          # second threshold (V1), TF and TR only: xi_0.8, for large domains
HIGH_FAMILIES = ("TF", "TR")
# Why two thresholds (V1, DECISIONS 2026-11-28). With the threshold at 1/2 the measurable domain
# sizes are about 2a-4a (TF) and 3a-8a (TR): TF saturates the box early (its domains share one
# orientation, so a Bragg wave keeps catching several of them). A higher threshold does not widen
# the range, it shifts it to larger domains (0.8: 4a-8a for TF, 8a-16a for TR). Reporting both
# xi_1/2 and xi_0.8 covers 2a-8a (TF) and 3a-16a (TR). FIB and PEN keep only xi_1/2: a 0.05a
# jitter already brings their r down to ~0.8 (Debye-Waller), so xi_0.8 would fail P4.
MIN_CONTRAST = 0.2  # a window size is usable only if C_perf - C_RSA >= MIN_CONTRAST


# ---------------------------------------------------------------------------------------------
# One window
# ---------------------------------------------------------------------------------------------


def _polar_grid(k0: float, band: float, L: float) -> np.ndarray:
    """Half-annulus of wavevectors (|M(-k)| = |M(k)|, so angles in [0, pi) suffice), with steps of
    a quarter of the peak width 1/L in both directions."""
    dk = 0.25 / L
    radii = np.arange((1 - band) * k0, (1 + band) * k0 + dk / 2, dk)
    n_theta = max(8, int(np.ceil(np.pi * k0 / dk)))
    theta = np.arange(n_theta) * np.pi / n_theta
    R, T = np.meshgrid(radii, theta, indexing="ij")
    return np.stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()], axis=1)


def window_coherence(points: np.ndarray, k0: float, band: float, L: float,
                     grid: np.ndarray | None = None, refine: bool = True) -> float:
    """C_W for points (px, already restricted to one window and shifted so the window is
    [0, L)^2), with a Hann taper. Returns nan for an empty window."""
    if len(points) == 0:
        return np.nan
    u = points / L
    w = np.sin(np.pi * u[:, 0]) ** 2 * np.sin(np.pi * u[:, 1]) ** 2
    if w.sum() <= 1e-9:
        return np.nan
    if grid is None:
        grid = _polar_grid(k0, band, L)
    M = np.abs(fourier.weighted_sum(points, w, grid))
    best = int(np.argmax(M))
    c = float(M[best])
    if refine and len(points) >= 3:
        k, h = fourier.refine_peak(points, w, grid[best], scale=L, max_shift=1.0)
        if (1 - band) * k0 <= np.hypot(*k) <= (1 + band) * k0:
            c = max(c, h)
    return c


# ---------------------------------------------------------------------------------------------
# One image, all window sizes
# ---------------------------------------------------------------------------------------------


def image_coherence(points: np.ndarray, size: int, family: str,
                    window_sizes: tuple[int, ...] | None = None) -> dict[int, np.ndarray]:
    """C_W of every window, for every window size, for one image whose points (px) are given.

    Windows of side L tile the image with stride L/2 and lie entirely inside it.
    """
    g = geometry(size)
    window_sizes = g.window_sizes if window_sizes is None else window_sizes
    k0 = K0_PER_A[family] / g.a_px            # cycles per px
    out = {}
    for L in window_sizes:
        stride = max(1, L // 2)
        starts = range(0, size - L + 1, stride)
        grid = _polar_grid(k0, BAND, L)
        vals = []
        for y0 in starts:
            for x0 in starts:
                inside = ((points[:, 0] >= x0) & (points[:, 0] < x0 + L)
                          & (points[:, 1] >= y0) & (points[:, 1] < y0 + L))
                vals.append(window_coherence(points[inside] - (x0, y0), k0, BAND, L, grid))
        out[L] = np.array(vals)
    return out


# ---------------------------------------------------------------------------------------------
# Ensembles: profile, normalization, coherence length
# ---------------------------------------------------------------------------------------------


@dataclass
class Profile:
    """Window coherences of an ensemble of images: per_image[L] has shape (n_images,), the mean
    C_W over the windows of each image (nan-safe)."""
    family: str
    size: int
    window_sizes: tuple[int, ...]
    per_image: dict[int, np.ndarray]

    def mean(self, idx: np.ndarray | None = None) -> np.ndarray:
        """C(L) for each window size (mean over images, optionally a bootstrap subset)."""
        return np.array([np.nanmean(self.per_image[L] if idx is None else self.per_image[L][idx])
                         for L in self.window_sizes])

    @property
    def n_images(self) -> int:
        return len(self.per_image[self.window_sizes[0]])


def profile_from_points(point_sets: list[np.ndarray], size: int, family: str) -> Profile:
    """Profile of an ensemble given as point sets in px (e.g. exact points of calibration data)."""
    ws = geometry(size).window_sizes
    per = {L: [] for L in ws}
    for pts in point_sets:
        c = image_coherence(pts, size, family, ws)
        for L in ws:
            per[L].append(np.nanmean(c[L]) if np.any(np.isfinite(c[L])) else np.nan)
    return Profile(family, size, ws, {L: np.array(v) for L, v in per.items()})


def profile_from_images(images01: np.ndarray, family: str) -> Profile:
    """Profile of an ensemble of images in [0, 1]: points are detected first (``detect.py``)."""
    size = images01.shape[-1]
    return profile_from_points([detect(im).points for im in images01], size, family)


def normalized(C: np.ndarray, C_perf: np.ndarray, C_rsa: np.ndarray) -> np.ndarray:
    """r(L) = (C - C_RSA) / (C_perf - C_RSA): 1 = crystal-like, 0 = RSA-like."""
    return (C - C_rsa) / (C_perf - C_rsa)


def crossing(window_sizes: tuple[int, ...], r: np.ndarray, level: float = HALF) -> tuple[float, bool]:
    """Window size where r(L) first falls below ``level`` (log-linear interpolation).

    Returns (xi, censored). censored=True means r stays above the level up to the largest window,
    so xi >= max(window_sizes). If r is already below the level at the smallest window, xi is
    reported as that window size (lower end of the measurable range).
    """
    L = np.asarray(window_sizes, float)
    below = np.nonzero(r < level)[0]
    if len(below) == 0:
        return float(L[-1]), True
    i = below[0]
    if i == 0:
        return float(L[0]), False
    # interpolate in log L between (L[i-1], r[i-1]) and (L[i], r[i])
    t = (r[i - 1] - level) / (r[i - 1] - r[i])
    return float(np.exp(np.log(L[i - 1]) + t * (np.log(L[i]) - np.log(L[i - 1])))), False


@dataclass
class XiResult:
    xi: float                 # coherence length, px
    censored: str             # "" (measured), "above" (xi >= value) or "below" (xi <= value)
    ci: tuple[float, float]   # 95 % bootstrap interval, px
    level: float              # threshold on r(L) that defines this xi
    r: np.ndarray             # normalized profile r(L) on the usable window sizes
    window_sizes: tuple[int, ...]  # usable window sizes


def usable_windows(perf: Profile, rsa: Profile) -> np.ndarray:
    """Boolean mask of the window sizes where the references are at least MIN_CONTRAST apart."""
    return (perf.mean() - rsa.mean()) >= MIN_CONTRAST


def _xi(ws: np.ndarray, r: np.ndarray, level: float = HALF) -> tuple[float, str]:
    xi, above = crossing(tuple(ws), r, level)
    if above:
        return xi, "above"
    if r[0] < level:
        return xi, "below"
    return xi, ""


def coherence_length(p: Profile, perf: Profile, rsa: Profile, n_boot: int = 1000,
                     seed: int = 0, level: float = HALF) -> XiResult:
    """xi of an ensemble (window size where r(L) falls below ``level``), normalized by the
    perfect and RSA references of the same family and size."""
    ok = usable_windows(perf, rsa)
    ws = np.asarray(p.window_sizes)[ok]
    C_perf, C_rsa = perf.mean()[ok], rsa.mean()[ok]
    r = normalized(p.mean()[ok], C_perf, C_rsa)
    xi, cens = _xi(ws, r, level)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, p.n_images, p.n_images)
        boots.append(_xi(ws, normalized(p.mean(idx)[ok], C_perf, C_rsa), level)[0])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return XiResult(xi, cens, (float(lo), float(hi)), level, r, tuple(int(w) for w in ws))


def levels_for(family: str) -> tuple[float, ...]:
    return (HALF, HIGH) if family in HIGH_FAMILIES else (HALF,)


# ---------------------------------------------------------------------------------------------
# Local precision of the positions (guard against the Debye-Waller effect)
# ---------------------------------------------------------------------------------------------
#
# Random displacements of std sigma (per coordinate) lower every Bragg peak by about
# exp(-2 pi^2 |k|^2 sigma^2) (Debye-Waller factor). C_W therefore mixes two things: the size of
# the ordered domains (what xi should measure) and the precision of the positions. For FIB and
# PEN the peak used is far from the origin (|k| ~ 1.7-1.9 / a, against 1.155 / a for the
# triangular lattice), and a jitter of 0.1a already makes a perfect quasicrystal look like RSA.
# Guard (DECISIONS 2026-11-27): measure the position noise directly and flag xi as unreliable
# when it is too large. The two-peak correction (option 2) is planned for the paper.
#
# Estimator. In a perfect pattern, the distances between close neighbours take a few discrete
# values (the "modes": a and sqrt(3) a for the triangular lattice, 5 or 6 values for FIB and PEN).
# With jitter sigma per coordinate, each pair distance moves by the radial component of the
# difference of two displacements, of variance 2 sigma^2. So
#     s_raw = median over pairs of |d - nearest mode| / (0.674 sqrt(2))
# grows with sigma (pairs with both points >= 2a from the border, d < largest mode + 0.2a).
# For a Gaussian residual of std 2^(1/2) sigma, median |res| = 0.674 * 2^(1/2) sigma, so s_raw ~
# sigma. The median, not the RMS: pairs across a domain wall have arbitrary distances, and with
# the RMS a mosaic of perfect domains (D = 4a) looked like a 0.075a jitter; with the median it
# reads ~0 (domain walls are not imprecision).
# It is not an unbiased estimate of sigma: detection adds a little, and when the modes are close
# (FIB, PEN) a displaced distance gets assigned to the wrong mode, so s_raw saturates. It is
# monotone, which is all we need: it is calibrated per family on references with known jitter
# (``calibrate_metric.py``), and the threshold is s_raw of the 0.05a-jittered references.

SIGMA_LOC_MAX_A = 0.05      # jitter (in a) above which xi of FIB / PEN is flagged as unreliable
DW_SENSITIVE = ("FIB", "PEN", "PENR")
_MODES_CACHE: dict[str, np.ndarray] = {}


def distance_modes(family: str) -> np.ndarray:
    """Discrete neighbour distances (in a, below 1.8a) of a perfect pattern of the family."""
    from scipy.spatial import cKDTree

    base = {"TR": "TF", "PENR": "PEN"}.get(family, family)     # distances ignore the rotation
    if base not in _MODES_CACHE:
        p = sample_points(base, np.random.default_rng(0), 60.0)
        pairs = cKDTree(p).query_pairs(1.8, output_type="ndarray")
        d = np.round(np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1), 3)
        u, c = np.unique(d, return_counts=True)
        _MODES_CACHE[base] = u[c > 0.02 * len(d)]
    return _MODES_CACHE[base]


def mode_residuals(points: np.ndarray, size: int, family: str) -> np.ndarray:
    """d - (nearest mode), in a, for every close pair of one image (points in px)."""
    from scipy.spatial import cKDTree

    a = geometry(size).a_px
    m = distance_modes(family)
    if len(points) < 2:
        return np.array([])
    pairs = cKDTree(points).query_pairs((m.max() + 0.2) * a, output_type="ndarray")
    inner = np.all((points >= 2 * a) & (points < size - 2 * a), axis=1)
    pairs = pairs[inner[pairs[:, 0]] & inner[pairs[:, 1]]]
    d = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1) / a
    return np.min(np.abs(d[:, None] - m[None, :]), axis=1)


def s_raw(residuals: np.ndarray) -> float:
    """Raw position-noise statistic (in a) from pooled mode residuals."""
    return float(np.median(residuals) / (0.674 * 2.0 ** 0.5)) if len(residuals) else np.nan


def sigma_from_curve(s: float, curve_sigma: list[float], curve_s: list[float]) -> tuple[float, str]:
    """Invert the calibration curve s_raw(sigma). Returns (sigma in a, "" / "above" / "below")."""
    cs, ss = np.asarray(curve_sigma), np.asarray(curve_s)
    if s <= ss[0]:
        return float(cs[0]), "below"
    if s >= ss[-1]:
        return float(cs[-1]), "above"
    ss = np.maximum.accumulate(ss)   # guard against tiny non-monotone wiggles
    return float(np.interp(s, ss, cs)), ""


# ---------------------------------------------------------------------------------------------
# Calibration files (no xi without a calibration of the family and size)
# ---------------------------------------------------------------------------------------------
#
# results/calibration/<family>_<size>.json  metadata, reference profiles, s_raw(sigma) curve
# results/calibration/<family>_<size>.npz   per-image coherences of the two references
# Written by scripts/calibrate_metric.py. METRIC_VERSION changes with every change of the
# estimator, and a calibration made with another version is refused.

METRIC_VERSION = "V1"
CALIB_DIR = Path(__file__).resolve().parents[2] / "results" / "calibration"


def save_calibration(family: str, size: int, perf: Profile, rsa: Profile, meta: dict,
                     out_dir: Path = CALIB_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{family}_{size}"
    np.savez(stem.with_suffix(".npz"),
             **{f"perf_{L}": perf.per_image[L] for L in perf.window_sizes},
             **{f"rsa_{L}": rsa.per_image[L] for L in rsa.window_sizes})
    meta = {"family": family, "size": size, "metric_version": METRIC_VERSION,
            "window_sizes": list(perf.window_sizes), "k0_per_a": K0_PER_A[family], "band": BAND,
            "C_perf": perf.mean().tolist(), "C_rsa": rsa.mean().tolist(),
            "usable": usable_windows(perf, rsa).tolist(), **meta}
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return stem.with_suffix(".json")


def load_calibration(family: str, size: int, in_dir: Path = CALIB_DIR) -> tuple[Profile, Profile, dict]:
    """(perfect reference, RSA reference, metadata). Raises if missing or from another version."""
    stem = in_dir / f"{family}_{size}"
    if not stem.with_suffix(".json").exists():
        raise FileNotFoundError(f"no calibration for {family} at size {size}: run "
                                f"scripts/calibrate_metric.py --size {size}")
    meta = json.loads(stem.with_suffix(".json").read_text())
    if meta["metric_version"] != METRIC_VERSION:
        raise ValueError(f"calibration {stem.name} was made with metric {meta['metric_version']}, "
                         f"current is {METRIC_VERSION}: rerun scripts/calibrate_metric.py")
    z = np.load(stem.with_suffix(".npz"))
    ws = tuple(meta["window_sizes"])
    perf = Profile(family, size, ws, {L: z[f"perf_{L}"] for L in ws})
    rsa = Profile(family, size, ws, {L: z[f"rsa_{L}"] for L in ws})
    return perf, rsa, meta


def precision_flag(family: str, s: float, meta: dict) -> tuple[float, str, bool]:
    """(sigma_loc in a, censoring of the inversion, unreliable?) for an ensemble with s_raw = s."""
    sig, cens = sigma_from_curve(s, meta["curve_sigma_a"], meta["curve_s_raw"])
    unreliable = family in DW_SENSITIVE and s > meta["s_raw_threshold"]
    return sig, cens, unreliable
