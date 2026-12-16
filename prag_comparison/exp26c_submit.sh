#!/bin/bash
# Experiment 26c (needs experiments 26 and 26b finished on $WORK). Prepares the data on the login node, then submits
# 9 jobs (Qwen3-4B, 1 GPU each): teacher answers for the PRAG LoRA (P) and the text LoRA (T); arms PG, PGQ, PGQ03,
# PGX, Cp after teacher P; TGQ after teacher T; control C at once.
#   bash ~/function_vectors/prag_comparison/exp26c_submit.sh [path to popQA.tsv]   (default ~/PRAG/data/popqa/popQA.tsv)
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
POPQA=${1:-$HOME/PRAG/data/popqa/popQA.tsv}
[ -f "$POPQA" ] || { echo "popQA.tsv not found at $POPQA: give its path as the first argument"; exit 2; }
B=$WORK/exp26b/qwen3-4b/data
D=$WORK/exp26c/qwen3-4b/data
mkdir -p $D $WORK/exp26c/logs
for f in train_q10 wiki2026 heldout unasked smoke; do
  [ -f $D/$f.json ] || cp $FV/dataset_files/knowledge/wiki2026/exp26/$f.json $D/
  cmp $D/$f.json $FV/dataset_files/knowledge/wiki2026/exp26/$f.json
done
for f in general_known teacher_q10; do [ -f $D/$f.json ] || cp $B/$f.json $D/; done
[ -f $D/protect.json ] || $PY $FV/prag_comparison/exp26c_prepare.py --pairs $FV/findings/2026-12-15_qwen3-4b_more_pairs_losses/outputs/data/pairs.json \
  --data $FV/dataset_files/knowledge/wiki2026/exp26 --popqa "$POPQA" --out $D
echo "PRAG LoRAs (exp 26, epoch 10): $(ls $WORK/exp26/qwen3-4b/items/lora/ep10 | wc -l); text LoRAs (exp 26b, step 150): $(ls $WORK/exp26b/qwen3-4b/items/textlora/step150 | wc -l)"
J=$FV/prag_comparison/exp26c_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani -o $WORK/exp26c/logs/%x_%j.out "$@"; }
tp=$(sub -J e26c_teacherP --time=02:00:00 $J teacher P)
tt=$(sub -J e26c_teacherT --time=02:00:00 $J teacher T)
for a in PG PGQ PGQ03 PGX Cp; do echo "$a: $(sub -J e26c_$a --time=06:00:00 --dependency=afterok:$tp $J arm $a)"; done
echo "TGQ: $(sub -J e26c_TGQ --time=06:00:00 --dependency=afterok:$tt $J arm TGQ)"
echo "C: $(sub -J e26c_C --time=06:00:00 $J arm C)"
echo "teacher P: $tp, teacher T: $tt"
squeue --me
