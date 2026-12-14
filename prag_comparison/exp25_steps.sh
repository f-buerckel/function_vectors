#!/bin/bash
# Experiment 25: the work of one Slurm job (Qwen3-4B). Every step skips what is done, so a failed job can be resubmitted.
#   exp25_steps.sh gen          new training pairs (exp25_pairs.py); unchanged model and passage in prompt, without the blank
#   exp25_steps.sh vec <loss>   (ce | ce_text | kd)   smoke test (4 smoke questions, 20 pairs, 2 epochs), then 3, 10, 20 pairs: train, answer
# Answers without the trailing blank (exp23_run.py): every snapshot with the right passage, epoch 20 also with another
# document's passage (ctrl_oracle).
set -euo pipefail
: "${WORK:?}"
export EXP22_MODEL=qwen3-4b EXP22_ROOT=$WORK/exp25
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E=$WORK/exp25/qwen3-4b; D=$E/data
EV="$PY $FV/prag_comparison/exp23_run.py"
mkdir -p $E/eval $E/items $E/smoke/eval $E/smoke/items
step=$1; shift
case $step in
  gen)
    if [ ! -f $D/smoke_pairs/train_q20.json ]; then   # smoke: the passages of the 4 smoke questions
      $PY $FV/prag_comparison/exp25_pairs.py --src $WORK/exp22/qwen3-4b/data --out $D/smoke_pairs --limit 1
    fi
    [ -f $D/train_q20.json ] || $PY $FV/prag_comparison/exp25_pairs.py --src $WORK/exp22/qwen3-4b/data --out $D
    [ -f $E/eval/none.json ] || $EV eval --data wiki2026 --arm none --out $E/eval/none.json
    [ -f $E/eval/ceiling.json ] || $EV ceiling --data wiki2026 --out $E/eval/ceiling.json ;;
  vec)
    loss=$1
    s=$E/smoke/items/${loss}_q20
    [ -f $s/ep2/vectors.pt ] || { rm -rf $s; $PY $FV/prag_comparison/exp25_train.py --train $D/train_q20.json --keys_from $D/smoke.json --loss $loss --snaps 1 2 --out $s; }
    [ -f $E/smoke/eval/${loss}_q20_ep2.json ] || $EV eval --data smoke --arm vectors --store $s/ep2 --conds oracle ctrl_oracle --out $E/smoke/eval/${loss}_q20_ep2.json
    for n in 3 10 20; do
      d=$E/items/${loss}_q$n
      [ -f $d/ep20/vectors.pt ] || { rm -rf $d; $PY $FV/prag_comparison/exp25_train.py --train $D/train_q$n.json --loss $loss --snaps 5 10 20 --out $d; }
      for ep in 5 10 20; do
        c="oracle"; [ $ep = 20 ] && c="oracle ctrl_oracle"
        [ -f $E/eval/${loss}_q${n}_ep$ep.json ] || $EV eval --data wiki2026 --arm vectors --store $d/ep$ep --conds $c --out $E/eval/${loss}_q${n}_ep$ep.json
      done
    done ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
