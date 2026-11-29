#!/bin/bash
# One training run on one GPU; arguments are passed to scripts/train.py.
#   sbatch scripts/slurm/train.sbatch --family TF --size 128 --objective fm --n_s 8
#   sbatch --array=0-9 scripts/slurm/train.sbatch --wave configs/W1.tsv     (row = array index)
# Preemption and time limit: Slurm signals the batch shell (USR1 three minutes before the limit,
# TERM on preemption). The trap forwards USR1 to python, which finishes its step, writes last.pt
# and exits with code 3; the job is then requeued and resumes from last.pt.
#SBATCH -J lro-train
#SBATCH -p mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 06:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@180
#SBATCH -o logs/%x-%j.out
module load miniforge && source activate nn
export PYTHONPATH=$PWD/src:$PYTHONPATH
echo "job $SLURM_JOB_ID on $(hostname), restart count ${SLURM_RESTART_COUNT:-0}"
nvidia-smi -L
python -u scripts/train.py "$@" &
PID=$!
trap 'echo "signal received, asking python to checkpoint"; kill -USR1 $PID' USR1 TERM
wait $PID; CODE=$?
while kill -0 $PID 2>/dev/null; do wait $PID; CODE=$?; done   # wait returns early on a trap
echo "python exited with code $CODE"
# Requeue this task only. In an array, SLURM_JOB_ID of the last task is the array's master id,
# and "scontrol requeue <master id>" requeues every task of the array, running ones included
# (bug seen on W2b, 29/11): name the task as <array id>_<index> instead.
TARGET=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}
if [ "$CODE" -eq 3 ]; then scontrol requeue "${TARGET:-$SLURM_JOB_ID}"; fi
exit $CODE
