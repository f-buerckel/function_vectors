#!/bin/bash
# Experiment 31 (Qwen3-8B): smaller per-passage items that produce G's gated vectors (exp31_common.py, exp31_train.py).
# Every step skips what is done, so a failed job can be resubmitted.
#   exp31_steps.sh setup      (no GPU; run by exp31_submit.sh on the login node) copies experiment 28's data to
#                             $WORK/exp31/qwen3-8b/data; split.json: whole documents to the test side in a
#                             random.Random(0) order until >= 20 passages; smoke splits; test sets restricted to the
#                             test passages (<set>_c.json) for kind C
#   exp31_steps.sh lrA        kind A, d = 1024 / 8192 / 65536: lr 1e-2 and 3e-2 on the 7 smoke passages, 220 steps;
#                             lowest mean last-epoch example loss wins per d (-> lr/A_<d>.json)
#   exp31_steps.sh lrC        kind C, d = 8192: phase 1 only on the 7 smoke passages (all as train passages), 40 epochs,
#                             code lr 1e-2, shared lr 1e-4 / 3e-4 / 1e-3; lowest last-epoch example loss wins
#                             (-> lr/C.json, used for both d)
#   exp31_steps.sh arm A|C d  smoke (2 epochs; answering check against utils.predict), then the run, then answers
#                             (exp28_eval.py, own item only): A on all test sets, C on the test passages' questions
set -euo pipefail
: "${WORK:?}"
M=qwen3-8b; HF=Qwen/Qwen3-8B
export EXP22_MODEL=$M EXP22_ROOT=$WORK/exp31          # exp28_eval.py reads the test sets from $WORK/exp31/qwen3-8b/data
FV=$HOME/function_vectors
PY=$WORK/venvs/q3/bin/python
E=$WORK/exp31/$M; D=$E/data
EV="$PY $FV/prag_comparison/exp28_eval.py"
TR="$PY $FV/prag_comparison/exp31_train.py --model $HF --train $D/train_q10.json --protect $D/protect.json --protect_teacher $D/teacher_general.json"
mkdir -p $D $E/lr $E/eval $E/items $E/smoke/eval $E/smoke/items

step=$1; shift
case $step in
  setup)
    for f in train_q10 teacher_q10 smoke_teacher_q10 teacher_general protect smoke wiki2026 heldout unasked general_known; do
      [ -f $D/$f.json ] || cp $WORK/exp28/$M/data/$f.json $D/
    done
    [ -f $D/split.json ] || python3 - $D <<'P'
import json, random, sys
D = sys.argv[1]
keys = sorted(json.load(open(f"{D}/train_q10.json")))
docs = sorted({k.split("_")[0] for k in keys}); random.Random(0).shuffle(docs)
test = []
for d in docs:
    if len(test) >= 20: break
    test += [k for k in keys if k.split("_")[0] == d]
split = {"train": [k for k in keys if k not in test], "test": sorted(test)}
json.dump(split, open(f"{D}/split.json", "w"), indent=1)
sm = json.load(open(f"{D}/smoke.json"))["questions"]
own = sorted({q["oracle"] for q in sm}); ctrl = sorted({q["ctrl_oracle"] for q in sm} - set(own))
json.dump({"train": ctrl, "test": own}, open(f"{D}/smoke_split.json", "w"), indent=1)
json.dump({"train": sorted(set(own) | set(ctrl)), "test": []}, open(f"{D}/smoke_all_train.json", "w"), indent=1)
for s in ("wiki2026", "heldout", "unasked", "general_known"):
    d = json.load(open(f"{D}/{s}.json"))
    d["questions"] = [q for q in d["questions"] if q["oracle"] in split["test"]]
    json.dump(d, open(f"{D}/{s}_c.json", "w"), indent=1, ensure_ascii=False)
    print(f"{s}_c: {len(d['questions'])} questions", flush=True)
print(f"split: train {len(split['train'])}, test {len(split['test'])} passages ({sorted({k.split('_')[0] for k in test})}); "
      f"smoke split train {ctrl}, test {own}", flush=True)
P
    ;;
  lrA)
    for d in 1024 8192 65536; do
      for lr in 1e-2 3e-2; do
        o=$E/lr/A_${d}_lr$lr
        [ -f $o/train.json ] || { rm -rf $o; $TR --kind A --d $d --lr $lr --teacher $D/smoke_teacher_q10.json --keys_from $D/smoke.json --out $o; }
      done
    done
    $PY - $E/lr <<'P'
import json, sys
d = sys.argv[1]
for dd in (1024, 8192, 65536):
    loss = {}
    for lr in ("1e-2", "3e-2"):
        pp = json.load(open(f"{d}/A_{dd}_lr{lr}/train.json"))["per_passage"].values()
        loss[lr] = sum(x["last_epoch_example_loss"] for x in pp) / len(pp)
    best = min(loss, key=loss.get)
    json.dump({"lr": best, "mean_last_epoch_example_loss": loss}, open(f"{d}/A_{dd}.json", "w"), indent=1)
    print(f"A d={dd}: {loss} -> lr {best}", flush=True)
P
    ;;
  lrC)
    for lr in 1e-4 3e-4 1e-3; do
      o=$E/lr/C_8192_lr$lr
      [ -f $o/train.json ] || { rm -rf $o; $TR --kind C --d 8192 --lr 1e-2 --lr_shared $lr --split $D/smoke_all_train.json --phase1_only --teacher $D/smoke_teacher_q10.json --out $o; }
    done
    $PY - $E/lr <<'P'
import json, sys
d = sys.argv[1]
loss = {lr: json.load(open(f"{d}/C_8192_lr{lr}/train.json"))["phase1"]["last_epoch_example_loss"] for lr in ("1e-4", "3e-4", "1e-3")}
best = min(loss, key=loss.get)
json.dump({"lr_shared": best, "phase1_last_epoch_example_loss": loss}, open(f"{d}/C.json", "w"), indent=1)
print(f"C: {loss} -> shared lr {best}", flush=True)
P
    ;;
  arm)
    a=$1; dd=$2; n=${a}_$dd
    case $a in
      A) lr=$($PY -c "import json; print(json.load(open('$E/lr/A_$dd.json'))['lr'])")
         X="--kind A --d $dd --lr $lr"; SX="--keys_from $D/smoke.json"; FX=""; SFX="" ;;
      C) ls=$($PY -c "import json; print(json.load(open('$E/lr/C.json'))['lr_shared'])")
         X="--kind C --d $dd --lr 1e-2 --lr_shared $ls"; SX="--split $D/smoke_split.json --epochs1 2"; FX="--split $D/split.json"; SFX="_c" ;;
      *) echo "unknown arm $a"; exit 2 ;;
    esac
    o=$E/smoke/items/$n
    [ -f $o/train.json ] || { rm -rf $o; $TR $X $SX --epochs 2 --teacher $D/smoke_teacher_q10.json --out $o; }
    [ -f $E/smoke/eval/${n}.json ] || $EV --data smoke --store $o/ep20 --conds oracle --check --out $E/smoke/eval/${n}.json
    o=$E/items/$n
    [ -f $o/train.json ] || { rm -rf $o; $TR $X $FX --teacher $D/teacher_q10.json --out $o; }
    for x in wiki2026 heldout unasked general_known; do
      [ -f $E/eval/${n}_$x.json ] || $EV --data $x$SFX --store $o/ep20 --conds oracle --out $E/eval/${n}_$x.json
    done ;;
  *) echo "unknown step $step"; exit 2 ;;
esac
