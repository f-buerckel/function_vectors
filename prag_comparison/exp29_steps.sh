#!/bin/bash
# Experiment 29: the work of one Slurm job (Qwen3-4B; nothing is trained). Every step skips what is done.
#   exp29_steps.sh check              exp29_check.py: batched answering and own LoRA hooks against exps 26/27, PEFT's
#                                     merge and utils.predict; worst-case memory and time
#   exp29_steps.sh arm G|S|PRAG|C|none   all conditions of one arm (exp29_eval.py)
# Items: G, S = exp 27 (epoch 20); PRAG = exp 26's PRAG LoRA (epoch 10); C = exp 26c's fresh LoRA (epoch 20).
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E=$WORK/exp29/qwen3-4b
SETS=$FV/dataset_files/knowledge/wiki2026/exp29/sets.json
mkdir -p $E/eval
step=$1; shift
case $step in
  check)
    [ -f $E/check.json ] || $PY $FV/prag_comparison/exp29_check.py --sets $SETS --e27 $WORK/exp27/qwen3-4b --e26 $WORK/exp26/qwen3-4b --e26c $WORK/exp26c/qwen3-4b --out $E/check.json ;;
  arm)
    a=$1
    case $a in
      G|S)  ST=$WORK/exp27/qwen3-4b/items/$a/ep20 ;;
      PRAG) ST=$WORK/exp26/qwen3-4b/items/lora/ep10 ;;
      C)    ST=$WORK/exp26c/qwen3-4b/items/C/ep20 ;;
      none) ST="" ;;
      *) echo "unknown arm $a"; exit 2 ;;
    esac
    [ -f $E/eval/$a.json ] || $PY $FV/prag_comparison/exp29_eval.py --arm $a ${ST:+--store $ST} --sets $SETS --out $E/eval/$a.json ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
