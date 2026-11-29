#!/bin/bash
# Sampling + evaluation + Jacobian of finished runs, on the Mac (MPS), as they finish on Engaging.
# Loops until every run of the given waves is analysed. The cluster's GPUs stay on training
# (the per-user GPU cap would otherwise make the sampling jobs wait for the whole wave).
# Usage: bash scripts/analyze_local.sh configs/W1.tsv configs/W1u.tsv
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
NAMES=$($PY -c "
import sys
from lro.config import read_wave
for w in sys.argv[1:]:
    for c in read_wave(w): print(c.name)" "$@")
while true; do
  bash scripts/fetch_results.sh >/dev/null 2>&1 || true
  left=0
  for n in $NAMES; do
    d=runs/$n
    if [ ! -f "$d/DONE" ]; then left=$((left + 1)); continue; fi
    if ! ls "$d"/samples/*.json >/dev/null 2>&1; then
      echo "$(date +%H:%M) sampling $n"
      $PY scripts/sample.py --run "$d" > "$d/sample.log" 2>&1 || echo "  sample.py failed, see $d/sample.log"
    fi
    if ! ls "$d"/jacobian_ema*.json >/dev/null 2>&1; then
      $PY scripts/jacobian.py --run "$d" > "$d/jacobian.log" 2>&1 || echo "  jacobian.py failed, see $d/jacobian.log"
      echo "$(date +%H:%M) done $n"
    fi
  done
  [ "$left" -eq 0 ] && break
  sleep 300
done
echo "all runs analysed"
