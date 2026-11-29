#!/bin/bash
# Submit one wave: a training job array (one task per line of the wave file).
# Sampling + evaluation + Jacobian run on the Mac as runs finish (scripts/analyze_local.sh):
# with the per-user cap of 6 GPUs, cluster sampling jobs would wait for the whole wave
# (DECISIONS 2026-11-28). SAMPLE=1 also submits the cluster sampling array (aftercorr).
# Usage (on Engaging, from the repo root): bash scripts/slurm/submit_wave.sh configs/W2a.tsv [max_parallel]
# GPUs: L40S only, on mit_normal_gpu (2 at a time per user) and mit_preemptable (4, can be
# preempted: the job is requeued and resumes from last.pt).
set -e
WAVE=$1; PAR=${2:-6}
N=$(grep -v '^#' "$WAVE" | tail -n +2 | grep -c .)
NAME=$(basename "$WAVE" .tsv)
# AFTER=<jobid>: start only once that job succeeded (e.g. the generation of new datasets)
DEP=${AFTER:+-d afterok:$AFTER}
T=$(sbatch --parsable -J "$NAME-train" -p mit_normal_gpu,mit_preemptable --gres=gpu:l40s:1 $DEP \
      --array=0-$((N - 1))%$PAR scripts/slurm/train.sbatch --wave "$WAVE")
echo "$NAME: $N runs, train array $T"
if [ "${SAMPLE:-0}" = "1" ]; then
  S=$(sbatch --parsable -J "$NAME-sample" -p mit_normal_gpu,mit_preemptable --gres=gpu:l40s:1 \
        --array=0-$((N - 1))%$PAR -d aftercorr:$T scripts/slurm/sample.sbatch --wave "$WAVE")
  echo "  sample array $S"
fi
