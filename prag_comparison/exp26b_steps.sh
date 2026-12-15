#!/bin/bash
# Experiment 26b: the work of one Slurm job (Qwen3-4B). Every step skips what is done, so a failed job can be resubmitted.
#   exp26b_steps.sh text       text-only LoRAs (smoke passages first, 2 steps), then all 81 passages (snapshots 50, 100,
#                              150 steps); storage check: unchanged model and the 3 snapshots; writes gate.json (go bar of
#                              the brief: held-out contains of step 150 at least 0.30 above the unchanged model)
#   exp26b_steps.sh comb P     vectors (experiment 26's best loss) on top of experiment 26's PRAG LoRA (epoch 10)
#   exp26b_steps.sh comb T     vectors (same loss) on top of the text LoRA (step 150); only if gate.json passed (or FORCE=1)
#                              comb: smoke (smoke passages, 2 epochs); P also checks that exp26b_eval.py reproduces
#                              experiment 26's LoRA answers; then pairs 1-10 (snapshots 10, 20) and answering
#   exp26b_steps.sh textonly   the text LoRA alone (step 150) answering, as experiment 26's LoRA arm (exp23_run.py)
# Data: $WORK/exp26b/qwen3-4b/data, prepared by exp26b_submit.sh (repository files + experiment 26's general_known and
# teacher answers + best_loss.json).
set -euo pipefail
: "${WORK:?}"
export EXP22_MODEL=qwen3-4b EXP22_ROOT=$WORK/exp26b
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E=$WORK/exp26b/qwen3-4b; D=$E/data
E26=$WORK/exp26/qwen3-4b
EV="$PY $FV/prag_comparison/exp23_run.py"
CE="$PY $FV/prag_comparison/exp26b_eval.py"
SETS="wiki2026 heldout unasked"
TL=$E/items/textlora
mkdir -p $E/eval $E/items $E/smoke/eval $E/smoke/items
LOSS=$($PY -c "import json; print(json.load(open('$D/best_loss.json'))['best'])")
T=""; ST=""
case $LOSS in kd|kd_text) T="--teacher $D/teacher_q10.json"; ST="--teacher $D/smoke_teacher.json" ;; esac
echo "experiment 26's best loss: $LOSS"

step=$1; shift
case $step in
  text)
    INIT=$HOME/PRAG/offline/qwen3-4b/rank=2_alpha=32/base_weight
    [ -f $E/smoke/textlora.done ] || {
      $PY $FV/prag_comparison/exp26b_textlora.py --train $D/train_q10.json --init $INIT --keys_from $D/smoke.json --snaps 1 2 --out $E/smoke/items/textlora
      touch $E/smoke/textlora.done; }
    $PY $FV/prag_comparison/exp26b_textlora.py --train $D/train_q10.json --init $INIT --snaps 50 100 150 --out $TL   # skips trained passages
    [ -f $E/eval/storage_none.json ] || $PY $FV/prag_comparison/exp26b_storage.py --data_dir $D --store none --out $E/eval/storage_none.json
    for s in 50 100 150; do
      [ -f $E/eval/storage_step$s.json ] || $PY $FV/prag_comparison/exp26b_storage.py --data_dir $D --store $TL/step$s --out $E/eval/storage_step$s.json
    done
    $PY - $E/eval <<'P'
import json, sys
s = lambda n: json.load(open(f"{sys.argv[1]}/storage_{n}.json"))["summary"]
base, t = s("none")["heldout"]["contains"], s("step150")["heldout"]["contains"]
g = {"heldout_unchanged": base, "heldout_step150": t, "difference": round(t - base, 4), "pass": t - base >= 0.30}
json.dump(g, open(f"{sys.argv[1]}/gate.json", "w"), indent=1)
print("storage gate:", g, flush=True)
P
    ;;
  comb)
    arm=$1
    case $arm in
      P) LS=$E26/items/lora/ep10; SLS=$E26/items/lora/ep10 ;;   # experiment 26's LoRAs cover the smoke passages too
      T) LS=$TL/step150; SLS=$TL/step150
         if [ "${FORCE:-0}" != 1 ] && ! $PY -c "import json, sys; sys.exit(0 if json.load(open('$E/eval/gate.json'))['pass'] else 1)"; then
           echo "storage gate not passed (gate.json): arm T skipped, as the brief says"; exit 0; fi ;;
      *) echo "arm P or T"; exit 2 ;;
    esac
    s=$E/smoke/items/${arm}_$LOSS
    [ -f $s/ep2/vectors.pt ] || { rm -rf $s; $PY $FV/prag_comparison/exp26b_train.py --train $D/train_q10.json --keys_from $D/smoke.json --loss $LOSS $ST --lora_store $SLS --snaps 1 2 --out $s; }
    [ -f $E/smoke/eval/${arm}_ep2.json ] || $CE --data smoke --lora_store $SLS --vec_store $s/ep2 --conds oracle wrong_lora --out $E/smoke/eval/${arm}_ep2.json
    if [ $arm = P ] && [ ! -f $E/smoke/eval/P_repro.json ]; then   # exp26b_eval.py against experiment 26's LoRA answers
      $CE --data wiki2026 --lora_store $LS --conds lora_only --limit 10 --out $E/smoke/eval/P_repro_run.json
      $PY - $E/smoke/eval/P_repro_run.json $E26/eval/lora_ep10_wiki2026.json $E/smoke/eval/P_repro.json <<'P'
import json, sys
a = {r["qid"]: r["text"] for r in json.load(open(sys.argv[1]))["rows"]}
b = {r["qid"]: r["text"] for r in json.load(open(sys.argv[2]))["rows"] if r["cond"] == "oracle" and r["qid"] in a}
same = sum(a[q] == b[q] for q in a)
for q in a:
    if a[q] != b[q]: print("differs:", q, repr(a[q]), "| exp26:", repr(b[q]))
print(f"reproduction of experiment 26's LoRA answers: {same} of {len(a)} identical", flush=True)
assert len(b) == len(a) and same >= len(a) - 1, "exp26b_eval.py does not reproduce experiment 26's answers"
json.dump({"identical": same, "of": len(a)}, open(sys.argv[3], "w"))
P
    fi
    d=$E/items/${arm}_$LOSS
    [ -f $d/ep20/vectors.pt ] || { rm -rf $d; $PY $FV/prag_comparison/exp26b_train.py --train $D/train_q10.json --loss $LOSS $T --lora_store $LS --snaps 10 20 --out $d; }
    for x in $SETS; do
      [ -f $E/eval/${arm}_ep20_$x.json ] || $CE --data $x --lora_store $LS --vec_store $d/ep20 --conds oracle ctrl_oracle wrong_lora --out $E/eval/${arm}_ep20_$x.json
      [ -f $E/eval/${arm}_ep10_$x.json ] || $CE --data $x --lora_store $LS --vec_store $d/ep10 --conds oracle --out $E/eval/${arm}_ep10_$x.json
      [ -f $E/eval/${arm}_ep20_vecsonly_$x.json ] || $EV eval --data $x --arm vectors --store $d/ep20 --conds oracle --out $E/eval/${arm}_ep20_vecsonly_$x.json
    done
    [ -f $E/eval/${arm}_ep20_general_known.json ] || $CE --data general_known --lora_store $LS --vec_store $d/ep20 --conds oracle --out $E/eval/${arm}_ep20_general_known.json ;;
  textonly)
    for x in $SETS; do
      [ -f $E/eval/textlora_$x.json ] || $EV eval --data $x --arm lora --store $TL/step150 --conds oracle ctrl_oracle --out $E/eval/textlora_$x.json
    done
    [ -f $E/eval/textlora_general_known.json ] || $EV eval --data general_known --arm lora --store $TL/step150 --conds oracle --out $E/eval/textlora_general_known.json ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
