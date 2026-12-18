#!/bin/bash
# Experiment 28 (Qwen3-8B; needs experiment 26c's protect.json on $WORK). Submits 4 jobs, 1 GPU each: setup, then
# arms G, C, CG after it.
#   bash ~/function_vectors/prag_comparison/exp28_submit.sh
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
[ -f $WORK/exp26c/qwen3-4b/data/protect.json ] || { echo "missing $WORK/exp26c/qwen3-4b/data/protect.json"; exit 2; }
[ -d $WORK/hf_cache/hub/models--Qwen--Qwen3-8B ] || { echo "Qwen3-8B not in $WORK/hf_cache (jobs run offline)"; exit 2; }
mkdir -p $WORK/exp28/logs
J=$FV/prag_comparison/exp28_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani -o $WORK/exp28/logs/%x_%j.out "$@"; }
t=$(sub -J e28_setup --time=03:00:00 $J setup)
for a in G C CG; do echo "$a: $(sub -J e28_$a --time=03:30:00 --dependency=afterok:$t $J arm $a)"; done
echo "setup: $t"
squeue --me
