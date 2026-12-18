#!/bin/bash
# Experiment 29: the check job, then the five arms with afterok on it (they start only if every check passed; if one
# fails, the arms stay pending with DependencyNeverSatisfied and have to be cancelled with scancel).
#   bash ~/function_vectors/prag_comparison/exp29_submit.sh          check + arms
#   bash ~/function_vectors/prag_comparison/exp29_submit.sh arms     arms only (check.json must say ok)
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
mkdir -p $WORK/exp29/logs
for d in $WORK/exp27/qwen3-4b/items/G/ep20 $WORK/exp27/qwen3-4b/items/S/ep20 $WORK/exp26/qwen3-4b/items/lora/ep10 $WORK/exp26c/qwen3-4b/items/C/ep20; do
  [ -e $d ] || { echo "missing $d"; exit 1; }
done
J=$FV/prag_comparison/exp29_job.sbatch
sub() { sbatch --parsable -p a100-galvani,a100-fat-galvani -o $WORK/exp29/logs/%x_%j.out "$@"; }
case ${1:-all} in
  all)   t=$(sub -J e29_check --time=01:00:00 $J check); echo "check: $t"
         for a in G S PRAG C none; do echo "$a: $(sub -J e29_$a --time=02:00:00 --dependency=afterok:$t $J arm $a)"; done ;;
  arms)  python3 -c "import json,sys; d=json.load(open('$WORK/exp29/qwen3-4b/check.json')); sys.exit(0 if d['ok'] else 1)" || { echo "check not passed"; exit 1; }
         for a in G S PRAG C none; do echo "$a: $(sub -J e29_$a --time=02:00:00 $J arm $a)"; done ;;
esac
squeue --me
