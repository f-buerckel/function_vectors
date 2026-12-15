#!/bin/bash
# Experiment 26: the work of one Slurm job (Qwen3-4B). Every step skips what is done, so a failed job can be resubmitted.
#   exp26_steps.sh gen          data from the repository; teacher answers (smoke passages, then all); unchanged model on
#                               all four sets; passage in prompt on wiki2026, heldout, unasked; PopQA questions the
#                               unchanged model answers (general_known)
#   exp26_steps.sh vec <loss>   (ce | ce_text | kd | kd_text) smoke (smoke passages, 2 epochs), then pairs 1-10: train
#                               (snapshots 10, 20), answer
#   exp26_steps.sh lora         smoke (smoke passages, 1 epoch), then PRAG's LoRA on pairs 1-10 (lr 3e-4, snapshots 5, 10), answer
# Answers without the trailing blank (exp23_run.py). Last snapshot: right passage and another document's passage on
# wiki2026, heldout, unasked, and right passage on general_known; first snapshot: right passage on wiki2026, heldout, unasked.
set -euo pipefail
: "${WORK:?}"
export EXP22_MODEL=qwen3-4b EXP22_ROOT=$WORK/exp26
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E=$WORK/exp26/qwen3-4b; D=$E/data
EV="$PY $FV/prag_comparison/exp23_run.py"
SETS="wiki2026 heldout unasked"
mkdir -p $D $E/eval $E/items $E/smoke/eval $E/smoke/items

answer() {   # answer <arm> <store> <name> <first|last>
  local arm=$1 st=$2 name=$3 when=$4
  for s in $SETS; do
    c="oracle"; [ $when = last ] && c="oracle ctrl_oracle"
    [ -f $E/eval/${name}_$s.json ] || $EV eval --data $s --arm $arm --store $st --conds $c --out $E/eval/${name}_$s.json
  done
  if [ $when = last ]; then
    [ -f $E/eval/${name}_general_known.json ] || $EV eval --data general_known --arm $arm --store $st --conds oracle --out $E/eval/${name}_general_known.json
  fi
}

step=$1; shift
case $step in
  gen)
    for f in train_q10 wiki2026 heldout unasked general smoke; do
      [ -f $D/$f.json ] || cp $FV/dataset_files/knowledge/wiki2026/exp26/$f.json $D/
      cmp $D/$f.json $FV/dataset_files/knowledge/wiki2026/exp26/$f.json
    done
    [ -f $D/smoke_teacher.json ] || $PY $FV/prag_comparison/exp26_teacher.py --train $D/train_q10.json --keys_from $D/smoke.json --out $D/smoke_teacher.json
    [ -f $D/teacher_q10.json ] || $PY $FV/prag_comparison/exp26_teacher.py --train $D/train_q10.json --out $D/teacher_q10.json
    for s in $SETS general; do
      [ -f $E/eval/none_$s.json ] || $EV eval --data $s --arm none --out $E/eval/none_$s.json
    done
    for s in $SETS; do
      [ -f $E/eval/ceiling_$s.json ] || $EV ceiling --data $s --out $E/eval/ceiling_$s.json
    done
    [ -f $D/general_known.json ] || $PY - $D $E/eval/none_general.json <<'P'
import json, sys
d = json.load(open(f"{sys.argv[1]}/general.json"))
right = {r["qid"] for r in json.load(open(sys.argv[2]))["rows"] if r["contains"]}
d["questions"] = [q for q in d["questions"] if q["qid"] in right]
json.dump(d, open(f"{sys.argv[1]}/general_known.json", "w"), indent=1, ensure_ascii=False)
print(f"general_known: {len(d['questions'])} of 600 questions answered by the unchanged model", flush=True)
P
    ;;
  vec)
    loss=$1; T=""; ST=""
    case $loss in kd|kd_text) T="--teacher $D/teacher_q10.json"; ST="--teacher $D/smoke_teacher.json" ;; esac
    s=$E/smoke/items/$loss
    [ -f $s/ep2/vectors.pt ] || { rm -rf $s; $PY $FV/prag_comparison/exp26_train.py --train $D/train_q10.json --keys_from $D/smoke.json --loss $loss $ST --snaps 1 2 --out $s; }
    [ -f $E/smoke/eval/${loss}_ep2.json ] || $EV eval --data smoke --arm vectors --store $s/ep2 --conds oracle ctrl_oracle --out $E/smoke/eval/${loss}_ep2.json
    d=$E/items/$loss
    [ -f $d/ep20/vectors.pt ] || { rm -rf $d; $PY $FV/prag_comparison/exp26_train.py --train $D/train_q10.json --loss $loss $T --snaps 10 20 --out $d; }
    answer vectors $d/ep10 ${loss}_ep10 first
    answer vectors $d/ep20 ${loss}_ep20 last ;;
  lora)
    [ -f $HOME/PRAG/offline/qwen3-4b/rank=2_alpha=32/base_weight/adapter_model.safetensors ] || $PY $FV/prag_comparison/exp22_run.py base
    s=$E/smoke/items/lora
    [ -f $E/smoke/eval/lora_ep1.json ] || { $PY $FV/prag_comparison/exp22_run.py train --data smoke --arm lora --lr 3e-4 --snaps 1 --out $s;
      $EV eval --data smoke --arm lora --store $s/ep1 --conds oracle ctrl_oracle --out $E/smoke/eval/lora_ep1.json; }
    d=$E/items/lora
    $PY $FV/prag_comparison/exp22_run.py train --data wiki2026 --arm lora --lr 3e-4 --snaps 5 10 --out $d   # skips trained passages
    answer lora $d/ep5 lora_ep5 first
    answer lora $d/ep10 lora_ep10 last ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
