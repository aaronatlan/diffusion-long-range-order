"""Wiener analysis per family (lro/wiener.py): spectrum, kernel width R_W(SNR), Wiener sampler.

For each family:
  1. P(q) and the mean from --n-spec training images (model range [-1, 1]);
     saved in results/wiener/P_<FAM>_<size>.npz (small, versioned: the evaluation needs it).
  2. R_W,50 and R_W,90 at the 9 SNR levels of models/rf.py (width of the Wiener kernel, same
     definition as the networks' R_eff); with the averaged |J| maps.
  3. 256 samples of the Wiener sampler (flow matching ODE, Heun 50, same seed as the networks),
     stored in runs/wiener/<FAM>_<size>/samples/ (not versioned) and evaluated with exactly the
     same code as the networks' samples (lro/evaluation.py).
Writes results/wiener/summary_<size>.json and prints a table.

Usage: python scripts/wiener.py --size 128 [--families TF,TR,PEN,FIB,RSA]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import torch

from lro import data as DATA
from lro import objectives as O
from lro import render as R
from lro import samplers as SA
from lro.evaluation import evaluate
from lro.models import rf
from lro.training import RUNS_DIR
from lro.wiener import Wiener, spectrum

OUT = Path(__file__).resolve().parents[1] / "results" / "wiener"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--families", default="TF,TR,PEN,FIB,RSA")
    ap.add_argument("--n-spec", type=int, default=2000)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fm = O.make("fm")
    summary = {"size": args.size, "n_spec": args.n_spec, "n": args.n, "seed": args.seed,
               "families": {}}
    old = OUT / f"summary_{args.size}.json"
    if old.exists():                  # running a few families (W2b) keeps the others' results
        summary["families"] = json.loads(old.read_text())["families"]
    for fam in args.families.split(","):
        t0 = time.time()
        train = DATA.load(fam, args.size, "train")
        P, mean = spectrum(np.asarray(train[:args.n_spec], dtype=np.float32) / 127.5 - 1.0)
        np.savez_compressed(OUT / f"P_{fam}_{args.size}.npz", P=P.astype(np.float32), mean=mean)
        w = Wiener(P, mean, fm)
        x_dummy = torch.zeros(1, 1, args.size, args.size)       # the kernel does not depend on it
        rw = rf.effective_rf(w, fm, x_dummy)
        maps = np.stack(rw.pop("maps"))
        np.savez_compressed(OUT / f"kernel_{fam}_{args.size}.npz", maps=maps, snr=np.array(rw["snr"]))
        x = SA.sample(w, fm, args.n, args.size, "heun", 50, seed=args.seed, batch=64)
        u8 = R.to_uint8(np.clip((x[:, 0].numpy() + 1.0) / 2.0, 0.0, 1.0))
        d = RUNS_DIR / "wiener" / f"{fam}_{args.size}" / "samples"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"heun50_n{args.n}_s{args.seed}.npy", u8)
        ev = evaluate(u8, fam, args.size, n_boot=args.n_boot, seed=args.seed)
        summary["families"][fam] = {"mean": mean, "R_W_50": rw["R_eff_50"], "R_W_90": rw["R_eff_90"],
                                    "fm_t": rw["fm_t"], "snr": rw["snr"], "samples": ev,
                                    "seconds": round(time.time() - t0, 1)}
        xi = ev.get("xi")
        print(f"{fam}: R_W,90 = {rw['R_eff_90']} (t_FM 0.1 -> 0.9); Wiener samples: "
              f"points/data {ev['count_ratio']:.2f}, clean {100 * ev['clean_fraction']:.0f} %, "
              f"xi_1/2 = {'n/a' if xi is None else ('>= ' if ev['xi_censored'] == 'above' else '<= ' if ev['xi_censored'] == 'below' else '') + f'{xi:.0f}'}"
              f"  ({time.time() - t0:.0f} s)", flush=True)
    (OUT / f"summary_{args.size}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
