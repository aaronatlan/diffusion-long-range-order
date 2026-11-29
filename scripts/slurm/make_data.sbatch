#!/bin/bash
# Datasets on Engaging (one CPU node, about 1 min for both sizes; see lro/data.py).
# Usage, from the repo root on the cluster:  sbatch scripts/slurm/make_data.sbatch
#SBATCH -J lro-data
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
set -e
module load miniforge && source activate nn
export PYTHONPATH=$PWD/src:$PYTHONPATH     # the package is used in place, nothing installed
git rev-parse HEAD 2>/dev/null || true
python -c "import numpy, scipy; print('numpy', numpy.__version__, 'scipy', scipy.__version__)"
# optional arguments: sizes and families, e.g.  sbatch scripts/slurm/make_data.sbatch 128 PENR,MTF
SIZES=${1:-"64 128"}; FAMS=${2:-TF,TR,PEN,RSA,FIB}
for S in $SIZES; do
  python scripts/make_data.py --size $S --families $FAMS --workers 16
done
du -sh data/processed/*
