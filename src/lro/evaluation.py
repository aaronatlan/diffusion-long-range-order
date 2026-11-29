"""Evaluation of a set of generated images: quality checks and coherence length.

One function used for every source of samples (trained networks in scripts/sample.py, the Wiener
sampler in scripts/wiener.py), so that all numbers come from exactly the same code. Detection on
the samples and on the reference data goes through detect.py in the same way.

Returned fields
  count_ratio     mean number of detected points per image / same on held-out data (G2: >= 0.95)
  clean_fraction  fraction of detected blobs with peak height in [0.75, 1.25] (data: ~100 %)
  sigma_loc_a     position noise (local-precision guard, metrics.py), in a
  xi, xi_ci, ...  coherence length at r = 1/2, with 95 % bootstrap CI and censoring
  xi08, ...       at r = 0.8 (TF and TR), flagged unreliable if sigma_loc > 0.05a
No xi without a calibration of the family and size.

MTF (mosaic of TF domains, positive control) is measured as TF: same peak, modes and
calibration; only the reference data for the counts (held-out MTF images) is its own.
"""

from __future__ import annotations

import numpy as np

from . import data as DATA
from . import metrics as M
from . import render as R
from .detect import detect

ORDERED = ("TF", "TR", "FIB", "PEN", "PENR", "MTF")
MEASURE_AS = {"MTF": "TF"}


def detection_stats(images01: np.ndarray, size: int, family: str) -> dict:
    counts, heights, points = [], [], []
    for im in images01:
        d = detect(im)
        counts.append(len(d.points))
        heights.append(d.heights)
        points.append(d.points)
    h = np.concatenate(heights) if heights else np.array([])
    res = (np.concatenate([M.mode_residuals(p, size, MEASURE_AS.get(family, family)) for p in points])
           if family in ORDERED else np.array([]))
    return {"count_mean": float(np.mean(counts)), "count_std": float(np.std(counts)),
            "clean_fraction": float(np.mean((h >= 0.75) & (h <= 1.25))) if len(h) else 0.0,
            "s_raw": M.s_raw(res) if len(res) else None, "points": points}


def evaluate(u8: np.ndarray, family: str, size: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """All checks on uint8 images (n, size, size) of the given family."""
    fam_m = MEASURE_AS.get(family, family)
    s = detection_stats(R.from_uint8(u8), size, family)
    val = DATA.load(family, size, "val")
    d = detection_stats(R.from_uint8(np.asarray(val[:len(u8)])), size, family)
    out = {"metric_version": M.METRIC_VERSION, "n": int(len(u8)),
           "count_mean": s["count_mean"], "count_mean_data": d["count_mean"],
           "count_ratio": s["count_mean"] / d["count_mean"],
           "clean_fraction": s["clean_fraction"], "clean_fraction_data": d["clean_fraction"]}
    try:
        perf, rsa, meta = M.load_calibration(fam_m, size)
    except (FileNotFoundError, ValueError) as e:
        out.update({"xi": None, "xi_note": str(e)})
        return out
    prof = M.profile_from_points(s["points"], size, fam_m)
    xr = M.coherence_length(prof, perf, rsa, n_boot=n_boot, seed=seed)
    sig, sc, unrel = M.precision_flag(fam_m, s["s_raw"], meta)
    out.update({"xi": xr.xi, "xi_censored": xr.censored, "xi_ci": list(xr.ci),
                "r": xr.r.tolist(), "window_sizes": list(xr.window_sizes),
                "sigma_loc_a": sig, "sigma_loc_censored": sc, "xi_unreliable": unrel})
    if M.HIGH in M.levels_for(fam_m):
        x8 = M.coherence_length(prof, perf, rsa, n_boot=n_boot, seed=seed, level=M.HIGH)
        # xi_0.8 is sensitive to position noise for every family (calibration V1: a 0.075a
        # jitter brings it to the floor for TF and TR): same guard as FIB / PEN at 1/2
        out.update({"xi08": x8.xi, "xi08_censored": x8.censored, "xi08_ci": list(x8.ci),
                    "r08": x8.r.tolist(),
                    "xi08_unreliable": bool(s["s_raw"] > meta["s_raw_threshold"])})
    return out
