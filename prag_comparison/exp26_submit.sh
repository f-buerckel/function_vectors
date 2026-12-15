#!/bin/bash
# Experiment 26: submits 6 jobs (Qwen3-4B, 1 GPU each): gen, then vectors ce, ce_text, kd, kd_text and the LoRA in
# parallel once gen succeeded.
#   bash ~/function_vectors/prag_comparison/exp26_submit.sh
set -euo pipefail
: "${WORK:?}"
mkdir -p $WORK/exp26/logs
J=$HOME/function_vectors/prag_comparison/exp26_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani -o $WORK/exp26/logs/%x_%j.out "$@"; }
g=$(sub -J e26_gen --time=02:00:00 $J gen)
for l in ce ce_text kd kd_text; do
  echo "vec $l: $(sub -J e26_$l --time=03:00:00 --dependency=afterok:$g $J vec $l)"
done
echo "lora: $(sub -J e26_lora --time=04:00:00 --dependency=afterok:$g $J lora)"
echo "gen: $g"
squeue --me
