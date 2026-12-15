#!/bin/bash
# Experiment 26b: run only after experiment 26 has finished (needs its PRAG LoRAs, its evaluations of the four vector
# losses, its teacher answers and general_known). Prepares the data on the login node, picks experiment 26's best loss
# (exp26b_best_loss.py), then submits 4 jobs (Qwen3-4B, 1 GPU each):
#   text (text LoRAs + storage check) and comb P at once; comb T and textonly after text succeeded
#   (comb T stops at once if the storage gate failed).
#   bash ~/function_vectors/prag_comparison/exp26b_submit.sh
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E26=$WORK/exp26/qwen3-4b
D=$WORK/exp26b/qwen3-4b/data
mkdir -p $D $WORK/exp26b/logs
for f in train_q10 wiki2026 heldout unasked smoke; do
  [ -f $D/$f.json ] || cp $FV/dataset_files/knowledge/wiki2026/exp26/$f.json $D/
  cmp $D/$f.json $FV/dataset_files/knowledge/wiki2026/exp26/$f.json
done
for f in general_known teacher_q10 smoke_teacher; do [ -f $D/$f.json ] || cp $E26/data/$f.json $D/; done
ls $E26/items/lora/ep10 | wc -l | xargs echo "experiment 26 PRAG LoRAs (epoch 10):"
[ -f $D/best_loss.json ] || $PY $FV/prag_comparison/exp26b_best_loss.py $E26/eval $D/heldout.json $D/best_loss.json
cat $D/best_loss.json
J=$FV/prag_comparison/exp26b_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani -o $WORK/exp26b/logs/%x_%j.out "$@"; }
t=$(sub -J e26b_text --time=02:00:00 $J text)
echo "comb P: $(sub -J e26b_P --time=05:00:00 $J comb P)"
echo "comb T: $(sub -J e26b_T --time=05:00:00 --dependency=afterok:$t $J comb T)"
echo "textonly: $(sub -J e26b_textonly --time=02:00:00 --dependency=afterok:$t $J textonly)"
echo "text: $t"
squeue --me
