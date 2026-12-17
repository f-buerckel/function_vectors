#!/bin/bash
# Experiment 27: the work of one Slurm job (Qwen3-4B). Every step skips what is done, so a failed job can be resubmitted.
#   exp27_steps.sh teacher     the unchanged model's answers to the 300 general protection questions
#   exp27_steps.sh arm V|S|G|K smoke run, then all 81 passages (snapshots 10, 20), answering with the epoch-20 snapshot
# Every arm: one item per passage on the plain model (no LoRA), kd_text + KL to the unchanged model on 2 general
# questions per step (lam 1), 20 epochs = 220 steps per passage, AdamW.
#   V  vectors at every position, lr 1e-2 (reference)      S  vectors from "The answer is" on, lr 1e-2
#   G  gated vectors, lr 1e-2                              K  prefix, 4 slots per layer, lr chosen on the 4 smoke
#                                                             passages from 1e-3 / 1e-2 by the last-epoch training loss
# Smoke (V, S, G): 2 epochs on the smoke passages, answered on the smoke set with --check (own greedy answering must
# match utils.predict). Answers: right passage and another document's on wiki2026, heldout, unasked; right passage
# on general_known.
set -euo pipefail
: "${WORK:?}"
export EXP22_MODEL=qwen3-4b EXP22_ROOT=$WORK/exp27
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E=$WORK/exp27/qwen3-4b; D=$E/data
TR="$PY $FV/prag_comparison/exp27_train.py --train $D/train_q10.json --teacher $D/teacher_q10.json --protect $D/protect.json --protect_teacher $D/teacher_general.json"
EV="$PY $FV/prag_comparison/exp27_eval.py"
SETS="wiki2026 heldout unasked"
mkdir -p $E/eval $E/items $E/smoke/eval $E/smoke/items

step=$1; shift
case $step in
  teacher)
    [ -f $D/teacher_general.json ] || $PY $FV/prag_comparison/exp27_teacher.py --protect $D/protect.json --out $D/teacher_general.json ;;
  arm)
    a=$1
    case $a in
      V|S|G) LR=0.01
        s=$E/smoke/items/$a
        [ -f $s/train.json ] || { rm -rf $s; $TR --kind $a --lr $LR --keys_from $D/smoke.json --snaps 1 2 --out $s; }
        [ -f $E/smoke/eval/${a}_ep2.json ] || $EV --data smoke --store $s/ep2 --conds oracle ctrl_oracle --check --out $E/smoke/eval/${a}_ep2.json ;;
      K)
        for lr in 0.001 0.01; do
          s=$E/smoke/items/K_lr$lr
          [ -f $s/train.json ] || { rm -rf $s; $TR --kind K --lr $lr --keys_from $D/smoke.json --snaps 20 --out $s; }
        done
        LR=$($PY - "$E/smoke/items" <<'PYEOF'
import json, sys
loss = {lr: (lambda t: sum(x["last_epoch_example_loss"] for x in t.values()) / len(t))(json.load(open(f"{sys.argv[1]}/K_lr{lr}/train.json"))["per_passage"]) for lr in ("0.001", "0.01")}
print(min(loss, key=loss.get)); print(f"K learning rate check, mean last-epoch example loss: {loss}", file=sys.stderr)
PYEOF
)
        echo "K: lr $LR" | tee $E/smoke/K_lr.txt
        [ -f $E/smoke/eval/K_ep20.json ] || $EV --data smoke --store $E/smoke/items/K_lr$LR/ep20 --conds oracle ctrl_oracle --out $E/smoke/eval/K_ep20.json ;;
      *) echo "unknown arm $a"; exit 2 ;;
    esac
    d=$E/items/$a
    [ -f $d/train.json ] || { rm -rf $d; $TR --kind $a --lr $LR --snaps 10 20 --out $d; }
    for x in $SETS; do
      [ -f $E/eval/${a}_ep20_$x.json ] || $EV --data $x --store $d/ep20 --conds oracle ctrl_oracle --out $E/eval/${a}_ep20_$x.json
    done
    [ -f $E/eval/${a}_ep20_general_known.json ] || $EV --data general_known --store $d/ep20 --conds oracle --out $E/eval/${a}_ep20_general_known.json ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
