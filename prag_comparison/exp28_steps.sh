#!/bin/bash
# Experiment 28: the work of one Slurm job (Qwen3-8B). Every step skips what is done, so a failed job can be resubmitted.
#   exp28_steps.sh setup        data (4B's pairs and test sets; loader alias fields qwen3-8b_qa/_rewrite = the 4B
#                               fields), PRAG's LoRA starting weights for 8B (exp22_run.py base, if missing), the 8B's
#                               distillation teacher (smoke passages, then all), general-question teacher, unchanged
#                               model on wiki2026 / heldout / unasked / 600 PopQA (-> general_known), passage in prompt
#   exp28_steps.sh arm G|C|CG   smoke (smoke passages, 2 epochs, answered on the smoke set with --check), then all 81
#                               passages (snapshots 10, 20), answering with the epoch-20 snapshot
# Arms (exp28_train.py, experiment 27's loss: kd_text, 220 steps per passage, AdamW):
#   G   gated vectors, lr 1e-2, KL to the unchanged model on 2 general questions per step (lam 1)
#   C   LoRA from PRAG's starting weights, lr 3e-4, no protection
#   CG  LoRA from PRAG's starting weights, lr 3e-4, the same protection as G
# Answers (exp28_eval.py): 40 tokens, scored at 20 (main) and 40; own and another document's item on wiki2026,
# heldout, unasked; own item on general_known.
set -euo pipefail
: "${WORK:?}"
M=qwen3-8b; HF=Qwen/Qwen3-8B
export EXP22_MODEL=$M EXP22_ROOT=$WORK/exp28
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E=$WORK/exp28/$M; D=$E/data
INIT=$HOME/PRAG/offline/$M/rank=2_alpha=32/base_weight
EV="$PY $FV/prag_comparison/exp28_eval.py"
E23="$PY $FV/prag_comparison/exp23_run.py"
SETS="wiki2026 heldout unasked"
mkdir -p $D $E/eval $E/items $E/smoke/eval $E/smoke/items

step=$1; shift
case $step in
  setup)
    for f in train_q10 wiki2026 heldout unasked general smoke; do
      [ -f $D/$f.json ] || $PY - $FV/dataset_files/knowledge/wiki2026/exp26/$f.json $D/$f.json <<'P'
import json, sys
d = json.load(open(sys.argv[1]))
if "passages" in d:   # exp20_common.load checks for the model's own augmentation fields: the 4B pairs under the 8B name
    for v in d["passages"].values():
        v["qwen3-8b_qa"], v["qwen3-8b_rewrite"] = v["qwen3-4b_qa"], v["qwen3-4b_rewrite"]
json.dump(d, open(sys.argv[2], "w"), indent=1, ensure_ascii=False)
P
    done
    [ -f $D/protect.json ] || cp $WORK/exp26c/qwen3-4b/data/protect.json $D/
    $PY $FV/prag_comparison/exp22_run.py base
    [ -f $D/smoke_teacher_q10.json ] || $PY $FV/prag_comparison/exp26_teacher.py --model $HF --train $D/train_q10.json --keys_from $D/smoke.json --out $D/smoke_teacher_q10.json
    [ -f $D/teacher_q10.json ] || $PY $FV/prag_comparison/exp26_teacher.py --model $HF --train $D/train_q10.json --out $D/teacher_q10.json
    [ -f $D/teacher_general.json ] || $PY $FV/prag_comparison/exp27_teacher.py --model $HF --protect $D/protect.json --out $D/teacher_general.json
    for s in $SETS general; do
      [ -f $E/eval/none_$s.json ] || $E23 eval --data $s --arm none --out $E/eval/none_$s.json
    done
    for s in $SETS; do
      [ -f $E/eval/ceiling_$s.json ] || $E23 ceiling --data $s --out $E/eval/ceiling_$s.json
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
  arm)
    a=$1
    case $a in
      G)  X="--kind G --lr 0.01 --lam_g 1" ;;
      C)  X="--kind L --lora_init $INIT --lr 3e-4 --lam_g 0" ;;
      CG) X="--kind L --lora_init $INIT --lr 3e-4 --lam_g 1" ;;
      *) echo "unknown arm $a"; exit 2 ;;
    esac
    TR="$PY $FV/prag_comparison/exp28_train.py --model $HF --train $D/train_q10.json --protect $D/protect.json --protect_teacher $D/teacher_general.json $X"
    s=$E/smoke/items/$a
    [ -f $s/train.json ] || { rm -rf $s; $TR --teacher $D/smoke_teacher_q10.json --keys_from $D/smoke.json --snaps 1 2 --out $s; }
    [ -f $E/smoke/eval/${a}_ep2.json ] || $EV --data smoke --store $s/ep2 --conds oracle ctrl_oracle --check --out $E/smoke/eval/${a}_ep2.json
    d=$E/items/$a
    [ -f $d/train.json ] || { rm -rf $d; $TR --teacher $D/teacher_q10.json --snaps 10 20 --out $d; }
    for x in $SETS; do
      [ -f $E/eval/${a}_ep20_$x.json ] || $EV --data $x --store $d/ep20 --conds oracle ctrl_oracle --out $E/eval/${a}_ep20_$x.json
    done
    [ -f $E/eval/${a}_ep20_general_known.json ] || $EV --data general_known --store $d/ep20 --conds oracle --out $E/eval/${a}_ep20_general_known.json ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
