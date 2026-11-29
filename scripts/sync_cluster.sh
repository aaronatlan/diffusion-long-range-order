#!/bin/bash
# Copy the repo to Engaging (code + .git + calibration files; no data, runs, logs or venv).
# Usage: bash scripts/sync_cluster.sh
set -e
# Excluded paths are never deleted on the cluster (no --delete-excluded): data, runs, logs and
# results/<run>/ produced there are safe. results/calibration/ comes from the Mac.
cd "$(dirname "$0")/.."
rsync -az --delete \
  --exclude .venv/ --exclude 'data/raw/*' --exclude 'data/processed/*' --exclude runs/ --exclude logs/ \
  --exclude '__pycache__/' --exclude .pytest_cache/ --exclude '*.egg-info/' \
  --include 'results/calibration/' --exclude 'results/*/' \
  ./ engaging:~/diffusion-long-range-order/
ssh engaging 'mkdir -p ~/diffusion-long-range-order/logs'
echo "synced to engaging:~/diffusion-long-range-order"
