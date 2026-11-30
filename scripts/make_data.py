"""Generate the training and held-out datasets (lro/data.py), then check them.

Check, on the first 200 images of every file: detection finds >= 99 % of the true points (the
same criterion as P6 of the calibration). It reads the images back from disk, so it also checks
that nothing went wrong when writing.

Usage:
    python scripts/make_data.py --size 128 --families TF,TR,PEN,PENR,RSA,MTF,FIB   # all families, 20k + 2k
    python scripts/make_data.py --size 64 --families TF --n-train 2000 --n-val 200   # quick
Writes data/processed/<size>/<FAM>_<split>.npy (+ .json). Seconds per family: see the .json.
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

from lro import data as DATA
from lro import detect as D
from lro import render as R
from lro.config import geometry


def check(family: str, size: int, split: str, seed: int, n_check: int = 200) -> float:
    """Detection rate on the first images, read back from the file."""
    arr = DATA.load(family, size, split)
    a = geometry(size).a_px
    found = total = 0
    for i in range(min(n_check, len(arr))):
        _, pts = DATA.make_image(family, size, DATA.seed_for(seed, size, family, split, i))
        inner = np.all((pts >= 1) & (pts < size - 1), axis=1)
        det = D.detect(R.from_uint8(arr[i])).points
        ti, _ = D.match(pts[inner], det, 0.25 * a)
        found += len(ti)
        total += int(inner.sum())
    return found / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--families", default="TF,TR,PEN,RSA,FIB")
    ap.add_argument("--n-train", type=int, default=20_000)
    ap.add_argument("--n-val", type=int, default=2_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    for fam in args.families.split(","):
        for split, n in (("train", args.n_train), ("val", args.n_val)):
            p = DATA.generate(fam, args.size, split, n, args.seed, args.workers)
            rate = check(fam, args.size, split, args.seed)
            meta = p.with_suffix(".json")
            m = json.loads(meta.read_text())
            m["detection_rate_first200"] = rate
            meta.write_text(json.dumps(m, indent=2))
            ok = "OK" if rate >= 0.99 else "PROBLEM"
            print(f"{fam:4s} {split:5s} n={n:6d}  {m['seconds']:6.1f} s  "
                  f"{m['points_per_image_mean']:.0f} pts/img  detection {100 * rate:.2f} %  {ok}",
                  flush=True)


if __name__ == "__main__":
    main()
