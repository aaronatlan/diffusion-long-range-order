"""Train one model (lro/training.py). Resumes automatically from runs/<name>/last.pt.

Usage:
    python scripts/train.py --wave configs/W1.tsv --row 3          # one line of a wave file
    python scripts/train.py --family TF --size 128 --objective fm --model hardrf --n_s 8 --steps 3000
Exit code 3 = stopped by a signal (preemption or time limit), last.pt written: requeue to resume.
"""
from __future__ import annotations

import argparse
import os

from lro.config import RunCfg, read_wave
from lro.training import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wave")
    ap.add_argument("--row", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    ap.add_argument("--family")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--objective", default="fm")
    ap.add_argument("--pred", default="")
    ap.add_argument("--model", default="hardrf")
    ap.add_argument("--n_s", type=int, default=0)
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--run-dir")
    args = ap.parse_args()
    if args.wave:
        cfg = read_wave(args.wave)[args.row]
    else:
        pred = args.pred or {"fm": "v", "ddpm": "eps"}[args.objective]
        cfg = RunCfg(family=args.family, size=args.size, objective=args.objective, pred=pred,
                     model=args.model, n_s=args.n_s, steps=args.steps, seed=args.seed,
                     batch=args.batch)
    print(f"run {cfg.name}: {cfg.to_dict()}", flush=True)
    train(cfg, run_dir=args.run_dir)


if __name__ == "__main__":
    main()
