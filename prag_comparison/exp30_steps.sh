#!/bin/bash
# Experiment 30: the work of one Slurm job (Qwen3-8B). Every step skips what is done, so a failed job can be resubmitted.
# Data and teachers are experiment 28's ($WORK/exp28/qwen3-8b/data, read only); everything new goes to $WORK/exp30.
#   exp30_steps.sh init           LoRA starting weights (exp30_init.py): L1 and L2 seeds 0-2, CG seeds 1-2
#   exp30_steps.sh lr L1|L2       learning rate of the small LoRA: 3e-4, 1e-3, 3e-3 on the smoke passages, seed 0,
#                                 20 epochs with protection; the lowest mean last-epoch example loss wins (-> lr/<V>.json)
#   exp30_steps.sh arm A S        A in G, CG, L1, L2; seed S: smoke (2 epochs, answering check), then all 81 passages
#                                 (20 epochs), answering as experiment 28 (exp28_eval.py)
# Every arm: experiment 27/28's loss (kd_text) with protection (lam 1, 2 general questions per step), 220 steps per passage.
set -euo pipefail
: "${WORK:?}"
M=qwen3-8b; HF=Qwen/Qwen3-8B
export EXP22_MODEL=$M EXP22_ROOT=$WORK/exp28          # exp28_eval.py reads the test sets from $WORK/exp28/qwen3-8b/data
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
D=$WORK/exp28/$M/data
E=$WORK/exp30/$M
EV="$PY $FV/prag_comparison/exp28_eval.py"
TR="$PY $FV/prag_comparison/exp30_train.py --model $HF --train $D/train_q10.json --protect $D/protect.json --protect_teacher $D/teacher_general.json --lam_g 1"
SETS="wiki2026 heldout unasked"
mkdir -p $E/inits $E/lr $E/eval $E/items $E/smoke/eval $E/smoke/items
for f in train_q10 teacher_q10 smoke_teacher_q10 teacher_general protect smoke wiki2026 heldout unasked general_known; do
  [ -f $D/$f.json ] || { echo "missing $D/$f.json"; exit 2; }
done

step=$1; shift
case $step in
  init)
    for ks in "L1 0" "L1 1" "L1 2" "L2 0" "L2 1" "L2 2" "CG 1" "CG 2"; do
      set -- $ks
      $PY $FV/prag_comparison/exp30_init.py --model $HF --kind $1 --seed $2 --out $E/inits/${1}_s$2
    done ;;
  lr)
    v=$1
    for lr in 3e-4 1e-3 3e-3; do
      o=$E/lr/${v}_lr$lr
      [ -f $o/train.json ] || { rm -rf $o; $TR --seed 0 --kind L --lora_init $E/inits/${v}_s0 --lr $lr --teacher $D/smoke_teacher_q10.json --keys_from $D/smoke.json --snaps 20 --out $o; }
    done
    $PY - $E/lr $v <<'P'
import json, sys
d, v = sys.argv[1], sys.argv[2]
loss = {}
for lr in ("3e-4", "1e-3", "3e-3"):
    pp = json.load(open(f"{d}/{v}_lr{lr}/train.json"))["per_passage"].values()
    loss[lr] = sum(x["last_epoch_example_loss"] for x in pp) / len(pp)
best = min(loss, key=loss.get)
json.dump({"lr": best, "mean_last_epoch_example_loss": loss}, open(f"{d}/{v}.json", "w"), indent=1)
print(f"{v}: mean last-epoch example loss {loss} -> lr {best}", flush=True)
P
    ;;
  arm)
    a=$1; s=$2
    case $a in
      G)     X="--kind G --lr 0.01" ;;
      CG)    X="--kind L --lora_init $E/inits/CG_s$s --lr 3e-4" ;;
      L1|L2) lr=$($PY -c "import json; print(json.load(open('$E/lr/$a.json'))['lr'])"); X="--kind L --lora_init $E/inits/${a}_s$s --lr $lr" ;;
      *) echo "unknown arm $a"; exit 2 ;;
    esac
    n=${a}_s$s
    o=$E/smoke/items/$n
    [ -f $o/train.json ] || { rm -rf $o; $TR --seed $s $X --teacher $D/smoke_teacher_q10.json --keys_from $D/smoke.json --snaps 1 2 --out $o; }
    [ -f $E/smoke/eval/${n}_ep2.json ] || $EV --data smoke --store $o/ep2 --conds oracle ctrl_oracle --check --out $E/smoke/eval/${n}_ep2.json
    o=$E/items/$n
    [ -f $o/train.json ] || { rm -rf $o; $TR --seed $s $X --teacher $D/teacher_q10.json --snaps 20 --out $o; }
    for x in $SETS; do
      [ -f $E/eval/${n}_$x.json ] || $EV --data $x --store $o/ep20 --conds oracle ctrl_oracle --out $E/eval/${n}_$x.json
    done
    [ -f $E/eval/${n}_general_known.json ] || $EV --data general_known --store $o/ep20 --conds oracle --out $E/eval/${n}_general_known.json ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
