#!/bin/bash
# Experiments 32-36: submits the jobs (1 GPU each) after exp32to36_setup.sh. Without arguments all five experiments,
# otherwise the named ones:  bash exp32to36_submit.sh [32] [33] [34] [35] [36]
# 36t: only the short overfitting test of 36 (one job; may be submitted while others run).
# 36l: only the long run of 36 (one job; may be submitted while others run).
# Jobs whose outputs exist are left out for the baselines and teachers of 36; jobs behind a failed one are cancelled.
# 34 waits for 32 when both are submitted here, and does nothing if 32 says NO-GO.
set -euo pipefail
: "${WORK:?}"
S=$HOME/function_vectors/prag_comparison; J=$S/exp32to36_job.sbatch
[ $# -gt 0 ] || set -- 32 33 34 35 36
# A storage failure can leave empty or cut-off json files, which the steps would take for finished: set them aside.
# Not while jobs of these experiments run (they may be writing).
if [ "$*" != 36t ] && [ "$*" != 36l ]; then
[ -z "$(squeue --me -h -o %j | grep '^e3[2-6]_')" ] || { echo "jobs of experiments 32-36 are still in the queue (squeue --me): wait or cancel them first"; exit 2; }
find $WORK/exp3[2-6] -name '*.json' -not -path '*/ckpt/*' -not -path '*/raw/*' | while read -r f; do
  python3 -c "import json, sys; json.load(open(sys.argv[1]))" "$f" 2>/dev/null || { mv "$f" "$f.broken"; echo "not readable, set aside: $f.broken"; }
done
fi
sub() { local e=$1; shift; sbatch --parsable -p a100-galvani,a100-fat-galvani --exclude=galvani-cn228 --kill-on-invalid-dep=yes -o $WORK/exp$e/logs/%x_%j.out "$@"; }
c=""
for e in "$@"; do
  case $e in
    32) [ -f $WORK/transcoders/qwen3-8b/layer_35.safetensors ] || { echo "transcoders missing: run exp32to36_setup.sh"; exit 2; }
        c=$(sub 32 -J e32_features --time=01:00:00 $J e32); echo "32 features: $c" ;;
    33) [ -f $WORK/venvs/d2l/ready ] || { echo "Doc-to-LoRA missing: run exp32to36_setup.sh"; exit 2; }
        echo "33 Doc-to-LoRA: $(sub 33 -J e33_d2l --time=02:00:00 $J e33)" ;;
    34) [ -n "$c" ] || [ -f $WORK/exp32/qwen3-8b/check.json ] || { echo "34 needs 32"; exit 2; }
        for a in T R; do
          l=$(sub 34 -J e34_lr_$a --time=01:00:00 ${c:+--dependency=afterok:$c} $J e34 lr $a)
          echo "34 $a: lr $l, arm $(sub 34 -J e34_$a --time=03:30:00 --dependency=afterok:$l $J e34 arm $a)"
        done ;;
    35) t=$(sub 35 -J e35_setup --time=02:00:00 $J e35 setup); echo "35 setup: $t"
        for a in G L1 CG; do echo "35 $a: $(sub 35 -J e35_$a --time=06:00:00 --dependency=afterok:$t $J e35 arm $a)"; done ;;
    36) E=$WORK/exp36/qwen3-4b; t=""
        [ -f $E/eval/ceiling_squad.json ] && echo "36 baselines: done" || echo "36 baselines: $(sub 36 -J e36_base --time=01:00:00 $J e36 base)"
        for i in 0 1 2 3; do [ -f $E/teacher/teacher_$i.pt ] || t=$t:$(sub 36 -J e36_teacher$i --time=01:30:00 $J e36 teacher $i); done
        [ -n "$t" ] && echo "36 teacher: ${t#:}" || echo "36 teacher: done"
        l=$(sub 36 -J e36_lr --time=01:30:00 ${t:+--dependency=afterok$t} $J e36 lr); echo "36 lr: $l"
        for n in 1000 5000 0; do echo "36 n=$n: $(sub 36 -J e36_n$n --time=07:00:00 --dependency=afterok:$l $J e36 arm $n)"; done ;;
    36t) [ -s $WORK/exp36/qwen3-4b/teacher/teacher_3.pt ] || { echo "36t needs the training data of 36"; exit 2; }
        echo "36 overfitting test: $(sub 36 -J e36_overfit --time=02:00:00 $J e36 overfit)" ;;
    36l) for i in 0 1 2 3; do [ -s $WORK/exp36/qwen3-4b/teacher/teacher_$i.pt ] || { echo "36l needs the training data of 36 (teacher_$i.pt)"; exit 2; }; done
        [ -z "$(squeue --me -h -o %j | grep -x e36_long)" ] || { echo "e36_long is already in the queue"; exit 2; }
        echo "36 long run: $(sub 36 -J e36_long --time=08:00:00 $J e36 long)" ;;
    *) echo "unknown experiment $e"; exit 2 ;;
  esac
done
squeue --me
