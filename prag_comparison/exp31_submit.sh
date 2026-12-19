#!/bin/bash
# Experiment 31 (Qwen3-8B; needs experiment 28's data and teachers in $WORK/exp28/qwen3-8b/data). Runs the setup on the
# login node (no GPU), then submits 7 jobs, 1 GPU each: lrA and lrC at once; arms A 1024 / 8192 / 65536 after lrA;
# arms C 1024 / 8192 after lrC. Excludes galvani-cn228 (all of experiment 30's first LoRA jobs failed there).
#   bash ~/function_vectors/prag_comparison/exp31_submit.sh
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
[ -f $WORK/exp28/qwen3-8b/data/teacher_q10.json ] || { echo "missing experiment 28's data in $WORK/exp28/qwen3-8b/data"; exit 2; }
[ -d $WORK/hf_cache/hub/models--Qwen--Qwen3-8B ] || { echo "Qwen3-8B not in $WORK/hf_cache (jobs run offline)"; exit 2; }
mkdir -p $WORK/exp31/logs
bash $FV/prag_comparison/exp31_steps.sh setup
J=$FV/prag_comparison/exp31_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani --exclude=galvani-cn228 -o $WORK/exp31/logs/%x_%j.out "$@"; }
la=$(sub -J e31_lrA --time=01:30:00 $J lrA); echo "lrA: $la"
lc=$(sub -J e31_lrC --time=01:30:00 $J lrC); echo "lrC: $lc"
for d in 1024 8192 65536; do echo "A $d: $(sub -J e31_A_$d --time=03:30:00 --dependency=afterok:$la $J arm A $d)"; done
for d in 1024 8192; do echo "C $d: $(sub -J e31_C_$d --time=04:00:00 --dependency=afterok:$lc $J arm C $d)"; done
squeue --me
