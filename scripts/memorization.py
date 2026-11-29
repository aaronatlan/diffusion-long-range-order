"""Memorization check (PLAN, analysis 4): is a model copying its training images?

For --n samples of a run and --n held-out images of the same family, the distance (RMS over
pixels, images in [0, 1]) to the nearest of the 20k training images. A model that copies its
training set has samples much closer to the training set than fresh images are; a model that
generates new images has the same distribution of distances as the held-out images (or larger,
if its samples are imperfect).
Note: TF is a 2-parameter family (random translation only), so 20k training images nearly cover
it and even fresh images are very close to a training image; compare with the held-out column.

Usage: python scripts/memorization.py configs/W1.tsv configs/W1u.tsv [--n 64]
Writes results/memorization_<waves>.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lro import data as DATA
from lro.config import read_wave
from lro.training import RUNS_DIR

OUT = Path(__file__).resolve().parents[1] / "results"


def nn_dist(x: np.ndarray, train: torch.Tensor) -> np.ndarray:
    x = torch.from_numpy(x.reshape(len(x), -1).astype(np.float32) / 255.0)
    d = torch.cat([torch.cdist(x[i:i + 16], train).min(1).values for i in range(0, len(x), 16)])
    return (d / x.shape[1] ** 0.5).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("waves", nargs="+")
    ap.add_argument("--n", type=int, default=64)
    args = ap.parse_args()
    cfgs = [c for w in args.waves for c in read_wave(w)]
    res, cache = {}, {}
    for cfg in cfgs:
        npy = sorted((RUNS_DIR / cfg.name / "samples").glob("*.npy"))
        if not npy:
            continue
        key = (cfg.family, cfg.size)
        if key not in cache:
            tr = np.asarray(DATA.load(cfg.family, cfg.size, "train"))
            train = torch.from_numpy(tr.reshape(len(tr), -1).astype(np.float32) / 255.0)
            held = nn_dist(np.asarray(DATA.load(cfg.family, cfg.size, "val")[:args.n]), train)
            cache[key] = (train, held)
        train, held = cache[key]
        smp = nn_dist(np.load(npy[-1], mmap_mode="r")[:args.n], train)
        res[cfg.name] = {"samples_median": float(np.median(smp)), "samples_min": float(smp.min()),
                         "heldout_median": float(np.median(held)), "heldout_min": float(held.min()),
                         "ratio_median": float(np.median(smp) / np.median(held))}
        r = res[cfg.name]
        print(f"{cfg.name:28s} samples {r['samples_median']:.3f} (min {r['samples_min']:.3f})   "
              f"held-out {r['heldout_median']:.3f} (min {r['heldout_min']:.3f})   ratio {r['ratio_median']:.2f}",
              flush=True)
    tag = "_".join(Path(w).stem for w in args.waves)
    (OUT / f"memorization_{tag}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
