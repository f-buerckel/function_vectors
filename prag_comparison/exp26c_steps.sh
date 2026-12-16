#!/bin/bash
# Experiment 26c: the work of one Slurm job (Qwen3-4B). Every step skips what is done, so a failed job can be resubmitted.
#   exp26c_steps.sh teacher P|T   the LoRA-only model's answers to the protection questions (smoke passages, then all)
#   exp26c_steps.sh arm <name>    smoke (smoke passages, 2 epochs, answered on the smoke set), then all 81 passages
#                                 (snapshots 10, 20) and answering with the epoch-20 snapshot
# Arms (vectors: lr 1e-2 on top of a frozen LoRA; LoRA: lr 3e-4, rank 2; 20 epochs = 220 steps per passage):
#   PG     vectors on PRAG LoRA, kd_text, general KL (lam_g 1)
#   PGQ    vectors on PRAG LoRA, kd_text, general + extra-question KL (1, 1)
#   PGQ03  as PGQ with lam_g = lam_q = 0.3
#   PGX    vectors on PRAG LoRA, kd + passage text as KL to the LoRA-only model, general KL (1)
#   TGQ    vectors on the text LoRA, kd_text, general + extra-question KL (1, 1)
#   C      control: a fresh LoRA (PRAG's starting weights) with the vectors' loss kd_text, no protection
#   Cp     control: experiment 26's PRAG LoRA trained further with PGQ's loss (kd_text, general + extra KL 1, 1)
# Answers: vector arms with exp26b_eval.py (LoRA + vectors; right passage and the right vectors with another document's
# LoRA on wiki2026, heldout, unasked; right passage on general_known); LoRA arms with exp23_run.py (right passage and
# another document's on the three sets; right passage on general_known).
set -euo pipefail
: "${WORK:?}"
export EXP22_MODEL=qwen3-4b EXP22_ROOT=$WORK/exp26c
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E=$WORK/exp26c/qwen3-4b; D=$E/data
PLORA=$WORK/exp26/qwen3-4b/items/lora/ep10
TLORA=$WORK/exp26b/qwen3-4b/items/textlora/step150
INIT=$HOME/PRAG/offline/qwen3-4b/rank=2_alpha=32/base_weight
EV="$PY $FV/prag_comparison/exp23_run.py"
CE="$PY $FV/prag_comparison/exp26b_eval.py"
TR="$PY $FV/prag_comparison/exp26c_train.py --train $D/train_q10.json --teacher $D/teacher_q10.json"
SETS="wiki2026 heldout unasked"
mkdir -p $E/eval $E/items $E/smoke/eval $E/smoke/items

step=$1; shift
case $step in
  teacher)
    L=$1; case $L in P) LS=$PLORA ;; T) LS=$TLORA ;; *) echo "P or T"; exit 2 ;; esac
    [ -f $D/smoke_teacher_protect_$L.json ] || $PY $FV/prag_comparison/exp26c_teacher.py --protect $D/protect.json --lora_store $LS --keys_from $D/smoke.json --out $D/smoke_teacher_protect_$L.json
    [ -f $D/teacher_protect_$L.json ] || $PY $FV/prag_comparison/exp26c_teacher.py --protect $D/protect.json --lora_store $LS --out $D/teacher_protect_$L.json ;;
  arm)
    a=$1
    case $a in
      PG)    L=P; X="--loss kd_text --lora_store $PLORA --lam_g 1 --lr 0.01" ;;
      PGQ)   L=P; X="--loss kd_text --lora_store $PLORA --lam_g 1 --lam_q 1 --lr 0.01" ;;
      PGQ03) L=P; X="--loss kd_text --lora_store $PLORA --lam_g 0.3 --lam_q 0.3 --lr 0.01" ;;
      PGX)   L=P; X="--loss kd --text_kl --lora_store $PLORA --lam_g 1 --lr 0.01" ;;
      TGQ)   L=T; X="--loss kd_text --lora_store $TLORA --lam_g 1 --lam_q 1 --lr 0.01" ;;
      C)     L=-; X="--loss kd_text --lora_init $INIT --lr 3e-4" ;;
      Cp)    L=P; X="--loss kd_text --lora_init $PLORA --lam_g 1 --lam_q 1 --lr 3e-4" ;;
      *) echo "unknown arm $a"; exit 2 ;;
    esac
    P=""; SP=""
    if [ $L != - ]; then P="--protect $D/protect.json --protect_teacher $D/teacher_protect_$L.json"; SP="--protect $D/protect.json --protect_teacher $D/smoke_teacher_protect_$L.json"; fi
    s=$E/smoke/items/$a
    [ -f $s/train.json ] || { rm -rf $s; $TR $X $SP --keys_from $D/smoke.json --snaps 1 2 --out $s; }
    d=$E/items/$a
    [ -f $d/train.json ] || { rm -rf $d; $TR $X $P --snaps 10 20 --out $d; }
    case $a in
      C|Cp)
        [ -f $E/smoke/eval/${a}_ep2.json ] || $EV eval --data smoke --arm lora --store $s/ep2 --conds oracle ctrl_oracle --out $E/smoke/eval/${a}_ep2.json
        for x in $SETS; do
          [ -f $E/eval/${a}_ep20_$x.json ] || $EV eval --data $x --arm lora --store $d/ep20 --conds oracle ctrl_oracle --out $E/eval/${a}_ep20_$x.json
        done
        [ -f $E/eval/${a}_ep20_general_known.json ] || $EV eval --data general_known --arm lora --store $d/ep20 --conds oracle --out $E/eval/${a}_ep20_general_known.json ;;
      *)
        case $L in P) LS=$PLORA ;; T) LS=$TLORA ;; esac
        [ -f $E/smoke/eval/${a}_ep2.json ] || $CE --data smoke --lora_store $LS --vec_store $s/ep2 --conds oracle wrong_lora --out $E/smoke/eval/${a}_ep2.json
        for x in $SETS; do
          [ -f $E/eval/${a}_ep20_$x.json ] || $CE --data $x --lora_store $LS --vec_store $d/ep20 --conds oracle wrong_lora --out $E/eval/${a}_ep20_$x.json
        done
        [ -f $E/eval/${a}_ep20_general_known.json ] || $CE --data general_known --lora_store $LS --vec_store $d/ep20 --conds oracle --out $E/eval/${a}_ep20_general_known.json ;;
    esac ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
