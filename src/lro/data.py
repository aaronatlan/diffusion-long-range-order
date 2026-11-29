"""Training and held-out datasets: generation (scripts/make_data.py) and loading (train.py).

One file per (size, family, split): data/processed/<size>/<FAM>_<split>.npy, an array of shape
(n, size, size), uint8 (I * 255, see render.py), plus a <FAM>_<split>.json with how it was made.

Design choices
--------------
- Seeds. Image i of (family, size, split) is drawn with its own generator, seeded by
  SeedSequence([DATA_TAG, seed, size, family id, split id, i]). Consequences: the dataset is
  reproducible bit for bit, it does not depend on the number of worker processes or on the order
  in which images are made, train and held-out images can never coincide (different split id),
  and none of them coincides with the images of scripts/calibrate_metric.py (DATA_TAG makes the
  seed list different).
- .npy, not .npz. A .npy file can be memory-mapped (np.load(..., mmap_mode="r")): training reads
  the batches it needs from disk without loading 330 MB per family in RAM in every process.
- Atomic writes. The array is filled in <name>.tmp.npy and renamed at the end, so an interrupted
  job never leaves a file that looks complete.
- No augmentation here. The only augmentation of the plan (180 degree rotation, which leaves every
  family's statistics unchanged) is applied on the fly at training time.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import patterns as P
from . import render as R
from .config import geometry

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
DATA_TAG = 7                     # separates the seed space of the datasets from the calibration
SPLITS = {"train": 0, "val": 1}
FAMILY_ID = {f: i for i, f in enumerate(P.FAMILIES_POINTS)}   # TF, TR, FIB, PEN, RSA, POI


def seed_for(seed: int, size: int, family: str, split: str, i: int) -> np.random.SeedSequence:
    return np.random.SeedSequence([DATA_TAG, seed, size, FAMILY_ID[family], SPLITS[split], i])


def make_image(family: str, size: int, ss: np.random.SeedSequence) -> tuple[np.ndarray, np.ndarray]:
    """(uint8 image, points in px) of one random pattern."""
    rng = np.random.default_rng(ss)
    pts = P.sample(family, rng, size / geometry(size).a_px)
    return R.to_uint8(R.render(pts, size)), pts * geometry(size).a_px


def _chunk(args):
    family, size, split, seed, start, stop = args
    imgs, counts = [], []
    for i in range(start, stop):
        img, pts = make_image(family, size, seed_for(seed, size, family, split, i))
        imgs.append(img)
        inside = np.all((pts >= 0) & (pts < size), axis=1)
        counts.append(int(inside.sum()))
    return start, np.stack(imgs), counts


def path(family: str, size: int, split: str, root: Path = DATA_DIR) -> Path:
    return root / str(size) / f"{family}_{split}.npy"


def generate(family: str, size: int, split: str, n: int, seed: int = 0, workers: int = 1,
             root: Path = DATA_DIR, chunk: int = 256) -> Path:
    """Write the dataset file and its metadata. Returns the .npy path."""
    out = path(family, size, split, root)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npy")
    arr = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(n, size, size))
    counts = np.zeros(n, int)
    jobs = [(family, size, split, seed, s, min(n, s + chunk)) for s in range(0, n, chunk)]
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(_chunk, jobs)
            for start, imgs, c in results:
                arr[start:start + len(imgs)] = imgs
                counts[start:start + len(imgs)] = c
    else:
        for job in jobs:
            start, imgs, c = _chunk(job)
            arr[start:start + len(imgs)] = imgs
            counts[start:start + len(imgs)] = c
    arr.flush()
    del arr
    os.replace(tmp, out)
    meta = {"family": family, "size": size, "split": split, "n": n, "seed": seed,
            "dtype": "uint8 (I * 255)", "a_px": geometry(size).a_px,
            "sigma_px": geometry(size).sigma_px, "points_per_image_mean": float(counts.mean()),
            "points_per_image_std": float(counts.std()), "seconds": round(time.time() - t0, 1),
            "git_hash": _git_hash()}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return out


def load(family: str, size: int, split: str, root: Path = DATA_DIR, mmap: bool = True) -> np.ndarray:
    """The uint8 array (n, size, size), memory-mapped by default."""
    p = path(family, size, split, root)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run scripts/make_data.py --size {size} --families {family}")
    return np.load(p, mmap_mode="r" if mmap else None)


def _git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).parent, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"
