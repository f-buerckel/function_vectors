#!/bin/bash
# Experiment 27 (needs experiment 26c's data on $WORK). Copies the data, then submits 5 jobs (Qwen3-4B, 1 GPU each):
# the general-question teacher, then arms V, S, G, K after it.
#   bash ~/function_vectors/prag_comparison/exp27_submit.sh
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
C=$WORK/exp26c/qwen3-4b/data
D=$WORK/exp27/qwen3-4b/data
mkdir -p $D $WORK/exp27/logs
for f in train_q10 teacher_q10 wiki2026 heldout unasked smoke general_known protect; do
  [ -f $D/$f.json ] || cp $C/$f.json $D/
  cmp $D/$f.json $C/$f.json
done
for f in train_q10 wiki2026 heldout unasked smoke; do cmp $D/$f.json $FV/dataset_files/knowledge/wiki2026/exp26/$f.json; done
J=$FV/prag_comparison/exp27_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani -o $WORK/exp27/logs/%x_%j.out "$@"; }
t=$(sub -J e27_teacher --time=00:30:00 $J teacher)
for a in V S G K; do echo "$a: $(sub -J e27_$a --time=02:30:00 --dependency=afterok:$t $J arm $a)"; done
echo "teacher: $t"
squeue --me
