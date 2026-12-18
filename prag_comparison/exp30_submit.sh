#!/bin/bash
# Experiment 30 (Qwen3-8B; needs experiment 28's data and teachers in $WORK/exp28/qwen3-8b/data). Submits 13 jobs,
# 1 GPU each: init; lr L1 and lr L2 after init; L1 and L2 seeds 0-2 after their lr job; CG seeds 1-2 after init;
# G seeds 1-2 at once. G and CG seed 0 are experiment 28's runs.
#   bash ~/function_vectors/prag_comparison/exp30_submit.sh
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
[ -f $WORK/exp28/qwen3-8b/data/teacher_q10.json ] || { echo "missing experiment 28's data in $WORK/exp28/qwen3-8b/data"; exit 2; }
[ -d $WORK/hf_cache/hub/models--Qwen--Qwen3-8B ] || { echo "Qwen3-8B not in $WORK/hf_cache (jobs run offline)"; exit 2; }
mkdir -p $WORK/exp30/logs
J=$FV/prag_comparison/exp30_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani -o $WORK/exp30/logs/%x_%j.out "$@"; }
i=$(sub -J e30_init --time=01:00:00 $J init); echo "init: $i"
for v in L1 L2; do
  l=$(sub -J e30_lr_$v --time=01:30:00 --dependency=afterok:$i $J lr $v); echo "lr $v: $l"
  for s in 0 1 2; do echo "$v seed $s: $(sub -J e30_${v}_s$s --time=03:30:00 --dependency=afterok:$l $J arm $v $s)"; done
done
for s in 1 2; do echo "CG seed $s: $(sub -J e30_CG_s$s --time=03:30:00 --dependency=afterok:$i $J arm CG $s)"; done
for s in 1 2; do echo "G seed $s: $(sub -J e30_G_s$s --time=03:30:00 $J arm G $s)"; done
squeue --me
