#!/bin/bash
# Experiment 25: submits 4 jobs (Qwen3-4B, 1 GPU each): gen, then ce, kd and ce_text in parallel once gen succeeded.
#   bash ~/function_vectors/prag_comparison/exp25_submit.sh
set -euo pipefail
: "${WORK:?}"
mkdir -p $WORK/exp25/logs
J=$HOME/function_vectors/prag_comparison/exp25_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani -o $WORK/exp25/logs/%x_%j.out "$@"; }
g=$(sub -J e25_gen --time=02:30:00 $J gen)
c=$(sub -J e25_ce --time=05:00:00 --dependency=afterok:$g $J vec ce)
k=$(sub -J e25_kd --time=05:00:00 --dependency=afterok:$g $J vec kd)
t=$(sub -J e25_cetext --time=05:00:00 --dependency=afterok:$g $J vec ce_text)
echo "submitted gen $g, ce $c, kd $k, ce_text $t"
squeue --me
