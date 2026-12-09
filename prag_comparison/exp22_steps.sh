#!/bin/bash
# Experiment 22: the work of one Slurm job. Every step skips what is already done, so a failed job can be resubmitted
# unchanged. EXP22_MODEL must be set (qwen3-4b | qwen3-8b | qwen3-14b | qwen3-32b).
#   exp22_steps.sh gen               the model writes its training data (exp22_augment.py), then exp22_prepare.py
#   exp22_steps.sh plain [smoke]     unchanged model (none.json) and passage in the prompt (ceiling.json)
#   exp22_steps.sh lora [smoke]      PRAG's LoRA: starting weights, training (lr 3e-4, saved after 2 and 5 epochs), answers
#   exp22_steps.sh vec <lr> [smoke]  vectors on all layers, own recipe (saved after 5, 10, 20 epochs), answers
# "smoke": the 4 questions with the longest passages, results under $WORK/exp22/<model>/smoke.
# Answers: every snapshot with the right passage (oracle); the last snapshot also with another document's (ctrl_oracle).
set -euo pipefail
: "${EXP22_MODEL:?}" "${WORK:?}"
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
R="$PY $FV/prag_comparison/exp22_run.py"
E=$WORK/exp22/$EXP22_MODEL
declare -A HFNAME=([qwen3-4b]=Qwen/Qwen3-4B [qwen3-8b]=Qwen/Qwen3-8B [qwen3-14b]=Qwen/Qwen3-14B [qwen3-32b]=Qwen/Qwen3-32B)
declare -A MAXTOK=([qwen3-4b]=600 [qwen3-8b]=600 [qwen3-14b]=400 [qwen3-32b]=300)   # padded tokens per forward pass (memory only)

step=$1; shift
if [ "$step" = gen ]; then
  if [ "$EXP22_MODEL" = qwen3-4b ]; then aug=$FV/dataset_files/knowledge/wiki2026/prag_augmented.json   # experiment 16
  else aug=$E/augmented.json; [ -f "$aug" ] || $PY $FV/prag_comparison/exp22_augment.py "${HFNAME[$EXP22_MODEL]}" "$aug"; fi
  $PY $FV/prag_comparison/exp22_prepare.py $FV/dataset_files/knowledge/wiki2026 $EXP22_MODEL "$aug" $E
  exit 0
fi

lr=""; [ "$step" = vec ] && { lr=$1; shift; }
data=wiki2026; out=$E
[ "${1:-}" = smoke ] && { data=smoke; out=$E/smoke; }
mkdir -p $out/eval $out/items
ev() {  # ev <arm> <store> <name> <conds...>
  local arm=$1 store=$2 name=$3; shift 3
  [ -f $out/eval/$name.json ] && { echo "done: $name"; return; }
  $R eval --data $data --arm $arm --store $store --conds "$@" --out $out/eval/$name.json
}

case $step in
  plain)
    [ -f $out/eval/none.json ] || $R eval --data $data --arm none --out $out/eval/none.json
    [ -f $out/eval/ceiling.json ] || $R ceiling --data $data --out $out/eval/ceiling.json ;;
  lora)
    $R base
    $R train --data $data --arm lora --lr 3e-4 --snaps 2 5 --out $out/items/L_lr0.0003   # skips trained passages
    ev lora $out/items/L_lr0.0003/ep2 L_lr0.0003_ep2 oracle
    ev lora $out/items/L_lr0.0003/ep5 L_lr0.0003_ep5 oracle ctrl_oracle ;;
  vec)
    d=$out/items/V_lr$lr
    if [ ! -f $d/ep20/vectors.pt ]; then
      rm -rf $d   # an interrupted training run is restarted from zero (2-15 min)
      $R train --data $data --arm vectors --recipe own --layers all --lr $lr --snaps 5 10 20 --max_tokens ${MAXTOK[$EXP22_MODEL]} --out $d
    fi
    ev vectors $d/ep5 V_lr${lr}_ep5 oracle
    ev vectors $d/ep10 V_lr${lr}_ep10 oracle
    ev vectors $d/ep20 V_lr${lr}_ep20 oracle ctrl_oracle ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
