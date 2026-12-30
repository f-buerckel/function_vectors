#!/bin/bash
# Experiments 32-36: the work of one Slurm job. Every step skips what is done, so a failed job can be resubmitted.
#   e32               do transcoder features recognise the passage's questions? (exp32_features.py; verdict GO / NO-GO)
#   e33               the released Doc-to-LoRA on wiki2026: 8 questions per set as a test, then all
#   e34 lr T|R        option A, learning rate (1e-2, 3e-2, 1e-1) on the smoke passages, 220 steps; lowest last-epoch loss
#   e34 arm T|R       smoke, all 81 passages, answers. T = transcoder gates, R = random gates.
#                     Both stop without work if experiment 32 says NO-GO (E34_FORCE=1 runs them anyway)
#   e35 setup         training pairs (4B), teachers (8B), unchanged model and passage in prompt on pop / squad
#   e35 arm G|L1|CG   the arms of experiments 28/30 (seed 0, same settings) on the 200 new passages
#   e36 base          unchanged 4B and passage in prompt on pop / squad
#   e36 teacher I     shard I of 4 of the hypernetwork's training data
#   e36 overfit       can the network learn passage-specific vectors at all? 64 passages, 1,000 steps, output scale 1 / 0.3 / 0.1
#   e36 long          the long run: all SQuAD training passages, 16,000 steps, output scale 0.1, stops itself (--guard 4000);
#                     then the items of all test passages and the answers, only if the items are passage-specific
#   e36 lr            learning rate 1e-4 / 3e-4: 800 steps on 5,000 passages, lowest validation loss with the own item
#   e36 arm N         train on N passages (0 = all), write the items of all test passages, answer
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors; S=$FV/prag_comparison; PY=$WORK/venvs/q3/bin/python
HF=Qwen/Qwen3-8B; M=qwen3-8b; D28=$WORK/exp28/$M/data
E32=$WORK/exp32/$M; E34=$WORK/exp34/$M; E35=$WORK/exp35/$M; E36=$WORK/exp36/qwen3-4b
pick() { $PY - "$@" <<'P'   # <out.json> <lr=train.json ...>: lowest mean last-epoch example loss
import json, sys
loss = {}
for x in sys.argv[2:]:
    lr, f = x.split("=", 1); pp = json.load(open(f))["per_passage"].values(); loss[lr] = sum(v["last_epoch_example_loss"] for v in pp) / len(pp)
best = min(loss, key=loss.get); json.dump({"lr": best, "mean_last_epoch_example_loss": loss}, open(sys.argv[1], "w"), indent=1); print(loss, "-> lr", best)
P
}
lr_of() { $PY -c "import json, sys; print(json.load(open(sys.argv[1]))['lr'])" $1; }

exp=$1; shift
case $exp in
  e32) [ -f $E32/check.json ] || $PY $S/exp32_features.py --model $HF --data $D28 --tc $WORK/transcoders/$M --out $E32 ;;

  e33)
    cd $WORK/doc-to-lora; export PYTHONPATH=$WORK/doc-to-lora/src
    X="$WORK/venvs/d2l/bin/python $S/exp33_d2l.py --ckpt $WORK/exp33/ckpt/qwen_4b_d2l/checkpoint-20000/pytorch_model.bin --data $D28"
    [ -f $WORK/exp33/smoke/d2l.json ] || $X --out $WORK/exp33/smoke --limit 8
    [ -f $WORK/exp33/eval/d2l.json ] || $X --out $WORK/exp33/eval ;;

  e34)
    v=$($PY -c "import json; print(json.load(open('$E32/check.json'))['verdict'])")
    if [ "$v" != GO ] && [ "${E34_FORCE:-0}" != 1 ]; then echo "experiment 32 says $v: option A not run (E34_FORCE=1 to run it anyway)"; exit 0; fi
    export EXP22_MODEL=$M EXP22_ROOT=$WORK/exp28
    step=$1; a=$2; mkdir -p $E34/lr $E34/eval $E34/items $E34/smoke
    T="$PY $S/exp34_run.py train $a $E32/gates.pt --seed 0 --lam_g 1 --model $HF --train $D28/train_q10.json --protect $D28/protect.json --protect_teacher $D28/teacher_general.json"
    EV="$PY $S/exp34_run.py eval"
    case $step in
      lr) for lr in 1e-2 3e-2 1e-1; do
            o=$E34/lr/${a}_lr$lr; [ -f $o/train.json ] || { rm -rf $o; $T --lr $lr --teacher $D28/smoke_teacher_q10.json --keys_from $D28/smoke.json --snaps 20 --out $o; }
          done
          pick $E34/lr/$a.json 1e-2=$E34/lr/${a}_lr1e-2/train.json 3e-2=$E34/lr/${a}_lr3e-2/train.json 1e-1=$E34/lr/${a}_lr1e-1/train.json ;;
      arm) lr=$(lr_of $E34/lr/$a.json)
          [ -f $E34/smoke/$a.json ] || $EV --data smoke --store $E34/lr/${a}_lr$lr/ep20 --conds oracle ctrl_oracle --check --out $E34/smoke/$a.json
          o=$E34/items/$a; [ -f $o/train.json ] || { rm -rf $o; $T --lr $lr --teacher $D28/teacher_q10.json --snaps 20 --out $o; }
          for x in wiki2026 heldout unasked; do [ -f $E34/eval/${a}_$x.json ] || $EV --data $x --store $o/ep20 --conds oracle ctrl_oracle --out $E34/eval/${a}_$x.json; done
          [ -f $E34/eval/${a}_general_known.json ] || $EV --data general_known --store $o/ep20 --conds oracle --out $E34/eval/${a}_general_known.json ;;
    esac ;;

  e35)
    export EXP22_MODEL=$M EXP22_ROOT=$WORK/exp35; D=$E35/data; step=$1; mkdir -p $E35/eval $E35/items $E35/smoke
    case $step in
      setup)
        [ -f $D/train_q10.json ] || $PY $S/exp35_pairs.py --data $D
        [ -f $D/smoke_teacher_q10.json ] || $PY $S/exp26_teacher.py --model $HF --train $D/train_q10.json --keys_from $D/smoke.json --out $D/smoke_teacher_q10.json
        [ -f $D/teacher_q10.json ] || $PY $S/exp26_teacher.py --model $HF --train $D/train_q10.json --out $D/teacher_q10.json
        for x in pop squad; do
          [ -f $E35/eval/none_$x.json ] || $PY $S/exp23_run.py eval --data $x --arm none --out $E35/eval/none_$x.json
          [ -f $E35/eval/ceiling_$x.json ] || $PY $S/exp23_run.py ceiling --data $x --out $E35/eval/ceiling_$x.json
        done ;;
      arm)
        a=$2; I=$WORK/exp30/$M
        case $a in
          G)  X="--kind G --lr 0.01" ;;
          L1) X="--kind L --lora_init $I/inits/L1_s0 --lr $(lr_of $I/lr/L1.json)" ;;
          CG) X="--kind L --lora_init $HOME/PRAG/offline/$M/rank=2_alpha=32/base_weight --lr 3e-4" ;;
          *) echo "unknown arm $a"; exit 2 ;;
        esac
        T="$PY $S/exp30_train.py --seed 0 --lam_g 1 --model $HF --train $D/train_q10.json --protect $D/protect.json --protect_teacher $D/teacher_general.json $X"
        EV="$PY $S/exp28_eval.py"
        o=$E35/smoke/items_$a; [ -f $o/train.json ] || { rm -rf $o; $T --teacher $D/smoke_teacher_q10.json --keys_from $D/smoke.json --snaps 2 --out $o; }
        [ -f $E35/smoke/$a.json ] || $EV --data smoke --store $o/ep2 --conds oracle ctrl_oracle --check --out $E35/smoke/$a.json
        o=$E35/items/$a; [ -f $o/train.json ] || { rm -rf $o; $T --teacher $D/teacher_q10.json --snaps 20 --out $o; }
        for x in pop squad; do [ -f $E35/eval/${a}_$x.json ] || $EV --data $x --store $o/ep20 --conds oracle ctrl_oracle --out $E35/eval/${a}_$x.json; done
        [ -f $E35/eval/${a}_general_known.json ] || $EV --data general_known --store $o/ep20 --conds oracle --out $E35/eval/${a}_general_known.json ;;
    esac ;;

  e36)
    export EXP22_MODEL=qwen3-4b EXP22_ROOT=$WORK/exp36; D=$E36/data; step=$1; mkdir -p $E36/eval $E36/lr $E36/runs
    TR="$PY $S/exp36_train.py"
    case $step in
      base)
        for x in pop squad; do
          [ -f $E36/eval/none_$x.json ] || $PY $S/exp23_run.py eval --data $x --arm none --out $E36/eval/none_$x.json
          [ -f $E36/eval/ceiling_$x.json ] || $PY $S/exp23_run.py ceiling --data $x --out $E36/eval/ceiling_$x.json
        done ;;
      teacher) [ -f $E36/teacher/teacher_$2.pt ] || $PY $S/exp36_teacher.py --squad $WORK/exp35/raw/train-v1.1.json --protect $D/protect.json --shard $2 --shards 4 --out $E36/teacher ;;
      overfit)
        for s in 1 0.3 0.1; do
          o=$E36/overfit/s$s; [ -f $o/train.json ] || $TR --teacher $E36/teacher --n 64 --steps 1000 --lr 1e-4 --out_scale $s --probe --val_every 200 --n_val 64 --max_hours 0.7 --out $o
        done ;;
      lr)
        for lr in 1e-4 3e-4; do $TR --teacher $E36/teacher --n 5000 --steps 800 --lr $lr --val_every 400 --max_hours 1 --out $E36/lr/lr$lr; done
        $PY - $E36/lr <<'P'
import json, sys
v = {lr: json.load(open(f"{sys.argv[1]}/lr{lr}/train.json"))["log"][-1]["val"]["own"] for lr in ("1e-4", "3e-4")}
b = min(v, key=v.get); json.dump({"lr": b, "validation_loss_own_item": v}, open(f"{sys.argv[1]}/lr.json", "w"), indent=1); print(v, "-> lr", b)
P
        ;;
      arm|long)
        if [ $step = long ]; then
          n=long; o=$E36/runs/long
          [ -f $o/train.json ] || $TR --teacher $E36/teacher --n 0 --steps 16000 --lr 1e-4 --out_scale 0.1 --guard 4000 --probe --val_every 500 --max_hours 5.5 --out $o
          $PY -c "import json, sys; t = json.load(open(sys.argv[1])); print('stopped:', t['stopped'], '| best:', t['best']); sys.exit(0 if t['usable'] else 1)" $o/train.json || { echo "items not passage-specific: nothing to answer"; exit 0; }
        else
          n=$2; o=$E36/runs/n$n; n=n$n
          [ -f $o/train.json ] || $TR --teacher $E36/teacher --n $2 --steps 8000 --lr $(lr_of $E36/lr/lr.json) --max_hours 5 --out $o
        fi
        [ -f $o/items_all/mem.pt ] || $TR --export $D --sets wiki2026 pop squad smoke general_known --name all --out $o
        EV="$PY $S/exp28_eval.py --store $o/items_all"
        [ -f $E36/eval/${n}_smoke.json ] || $EV --data smoke --conds oracle ctrl_oracle --check --out $E36/eval/${n}_smoke.json
        for x in wiki2026 heldout unasked pop squad; do [ -f $E36/eval/${n}_$x.json ] || $EV --data $x --conds oracle ctrl_oracle --out $E36/eval/${n}_$x.json; done
        [ -f $E36/eval/${n}_general_known.json ] || $EV --data general_known --conds oracle --out $E36/eval/${n}_general_known.json ;;
    esac ;;
  *) echo "unknown experiment $exp"; exit 2 ;;
esac
