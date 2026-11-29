"""Effective receptive field R_eff(SNR) of a trained run (models/rf.py), EMA weights.

Test images: the first --n held-out images of the run's family (seed-fixed noise).
Writes runs/<name>/jacobian_ema<step>.json (R_eff_50 and R_eff_90 per SNR, with R for hard-RF
models) and .npz (averaged |J| maps, centred, one per SNR, for figures).
Also the gap to the Wiener denoiser at the same SNRs (lro/wiener.py, PLAN analysis 3), if the
family's spectrum is in results/wiener/ (scripts/wiener.py):
    gap = mean (x0_hat_net - x0_hat_W)^2 / E_W,  mse_ratio = mean (x0_hat_net - x0)^2 / E_W,
    E_W = mean (x0_hat_W - x0)^2 (Wiener's own error).

Usage: python scripts/jacobian.py --run runs/TR_hrf34_fm-v_128_s0
       python scripts/jacobian.py --wave configs/W1u.tsv --row 0
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

from lro import data as DATA
from lro import objectives as O
from lro.config import RunCfg, read_wave
from lro.models import build, rf
from lro.training import RUNS_DIR, device
from lro.wiener import Wiener, gap_to_network

WIENER_DIR = Path(__file__).resolve().parents[1] / "results" / "wiener"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--wave")
    ap.add_argument("--row", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run) if args.run else RUNS_DIR / read_wave(args.wave)[args.row].name
    cfg = RunCfg.load(run / "config.json")
    snaps = sorted(int(m.group(1)) for p in run.glob("ema_*.pt")
                   if (m := re.fullmatch(r"ema_(\d+)\.pt", p.name)))
    step = args.step or snaps[-1]
    dev = device()
    net = build(cfg).to(dev)
    net.load_state_dict(torch.load(run / f"ema_{step}.pt", map_location=dev, weights_only=False)["ema"])
    obj = O.make(cfg.objective, cfg.pred)
    val = DATA.load(cfg.family, cfg.size, "val")
    x0 = torch.from_numpy(np.asarray(val[:args.n], dtype=np.float32))[:, None] / 127.5 - 1.0
    res = rf.effective_rf(net, obj, x0.to(dev), seed=args.seed)
    maps = np.stack(res.pop("maps"))
    pfile = WIENER_DIR / f"P_{cfg.family}_{cfg.size}.npz"
    if pfile.exists():
        z = np.load(pfile)
        w = Wiener(z["P"], float(z["mean"]), obj).to(dev)
        g = gap_to_network(net, obj, w, x0.to(dev), res["snr"], seed=args.seed)
        res["wiener_gap"], res["mse_ratio_to_wiener"] = g["gap"], g["mse_ratio"]
    res.update({"run": cfg.name, "ema_step": step, "n_images": args.n, "seed": args.seed,
                "R": cfg.receptive_field})
    stem = run / f"jacobian_ema{step}"
    stem.with_suffix(".json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(stem.with_suffix(".npz"), maps=maps, snr=np.array(res["snr"]))
    print(f"{cfg.name} (R = {cfg.receptive_field}), EMA {step}")
    nan = [float("nan")] * len(res["snr"])
    for t, r50, r90, g, m in zip(res["fm_t"], res["R_eff_50"], res["R_eff_90"],
                                 res.get("wiener_gap", nan), res.get("mse_ratio_to_wiener", nan)):
        print(f"  t_FM = {t:.1f}  R_eff,50 = {r50:3d}  R_eff,90 = {r90:3d}  "
              f"gap to Wiener = {g:.2f}  MSE / MSE_Wiener = {m:.2f}")


if __name__ == "__main__":
    main()
