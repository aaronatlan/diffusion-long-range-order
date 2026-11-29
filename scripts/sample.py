"""Generate samples from a trained run (EMA weights) and check their quality.

Writes runs/<name>/samples/<tag>.npy (uint8 images, n x S x S) and <tag>.json with:
  - count_ratio     mean number of detected points per sample / same on held-out data images.
                    Point G2 asks >= 0.95 (missing blobs); far above 1 would mean spurious blobs.
  - clean_fraction  fraction of detected blobs whose peak height is in [0.75, 1.25] (a clean
                    blob has height ~1 after the detector's rescaling); also on the data.
  - sigma_loc_a     position noise from the local-precision guard (metrics.py), in a
  - xi              coherence length with its 95 % CI and censoring, if a calibration of the
                    family and size exists (otherwise no xi is reported);
                    xi08 = same at the threshold 0.8 for TF and TR (metric V1)
Detection on the samples and on the data goes through exactly the same code (detect.py).

Usage: python scripts/sample.py --run runs/TF_hrf34_fm-v_128_s0 [--step 3000] [--n 256]
       python scripts/sample.py --wave configs/W1.tsv --row 3      (run of that line, runs/<name>)
       python scripts/sample.py --wave configs/W1.tsv --row 3 --eval-only
           re-evaluates the latest saved samples with the current metric (no new sampling): used
           when the metric changes version. The json records metric_version.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from lro import objectives as O
from lro import render as R
from lro import samplers as SA
from lro.config import RunCfg, read_wave
from lro.evaluation import evaluate
from lro.models import build
from lro.training import RUNS_DIR, device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--wave")
    ap.add_argument("--row", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--step", type=int, default=0, help="EMA snapshot (default: latest)")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--sampler", default="")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    run = Path(args.run) if args.run else RUNS_DIR / read_wave(args.wave)[args.row].name
    cfg = RunCfg.load(run / "config.json")
    snaps = sorted(int(m.group(1)) for p in run.glob("ema_*.pt")
                   if (m := re.fullmatch(r"ema_(\d+)\.pt", p.name)))
    step = args.step or snaps[-1]
    sampler = args.sampler or cfg.sampler
    n_steps = args.steps or cfg.sample_steps
    out = run / "samples"
    out.mkdir(exist_ok=True)
    tag = f"ema{step}_{sampler}{n_steps}_n{args.n}_s{args.seed}"
    dev = device()
    if args.eval_only:
        u8 = np.load(out / f"{tag}.npy")
        old = out / f"{tag}.json"
        t_sample = json.loads(old.read_text()).get("seconds_sampling") if old.exists() else None
    else:
        net = build(cfg).to(dev)
        net.load_state_dict(torch.load(run / f"ema_{step}.pt", map_location=dev,
                                       weights_only=False)["ema"])
        net.eval()
        obj = O.make(cfg.objective, cfg.pred)
        t0 = time.time()
        x = SA.sample(net, obj, args.n, cfg.size, sampler, n_steps, seed=args.seed, device=dev,
                      batch=args.batch)
        t_sample = round(time.time() - t0, 1)
        u8 = R.to_uint8(np.clip((x[:, 0].numpy() + 1.0) / 2.0, 0.0, 1.0))
        np.save(out / f"{tag}.npy", u8)

    summary = {"run": cfg.name, "ema_step": step, "sampler": sampler, "sample_steps": n_steps,
               "seed": args.seed, "device": dev, "seconds_sampling": t_sample,
               **evaluate(u8, cfg.family, cfg.size, n_boot=args.n_boot, seed=args.seed)}
    (out / f"{tag}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "r"}, indent=2))


if __name__ == "__main__":
    main()
