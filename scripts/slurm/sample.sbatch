#!/bin/bash
# Samples + quality check of one run (scripts/sample.py); arguments are passed through.
#   sbatch scripts/slurm/sample.sbatch --run runs/TF_hrf34_fm-v_128_s0
#   sbatch --array=0-13 -d aftercorr:<train array id> scripts/slurm/sample.sbatch --wave configs/W1.tsv
#SBATCH -J lro-sample
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
module load miniforge && source activate nn
export PYTHONPATH=$PWD/src:$PYTHONPATH
nvidia-smi -L
python -u scripts/sample.py "$@"
