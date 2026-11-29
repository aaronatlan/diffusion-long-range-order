#!/bin/bash
# Bring back from Engaging the small result files of every run (configs, logs, sample summaries,
# final EMA weights, a few samples) into runs/ on the Mac, for jacobian.py and make_figures.py.
# Usage: bash scripts/fetch_results.sh
set -e
cd "$(dirname "$0")/.."
rsync -az --prune-empty-dirs \
  --include '*/' --include 'config.json' --include 'log.csv' --include 'DONE' \
  --include 'samples/*.json' --include 'samples/*.npy' --include 'ema_30000.pt' \
  --include 'jacobian_*' --exclude '*' \
  engaging:~/diffusion-long-range-order/runs/ runs/
echo "fetched into runs/"
