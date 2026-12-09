#!/bin/bash
# Experiment 22: submits all jobs with their dependencies. Run on a Galvani login node after exp22_setup.sh.
#   bash exp22_submit.sh            4B, 8B, 32B
#   bash exp22_submit.sh fallback   14B instead of 32B (only if the 32B smoke test failed; cancel the 32B jobs first)
# Order: 4B runs at once (its training data exists) and is checked against experiment 21 (exp22_check4b.py).
# 8B and 32B first write their training data, then a smoke test on the 4 longest passages; their full jobs start
# only if both their smoke test and the 4B check succeed.
set -euo pipefail
: "${WORK:?}"
FV=$HOME/function_vectors
L=$WORK/exp22/logs; mkdir -p $L
sub() {  # sub <name> <gpus> <time> <model> <dependency or -> <step args...>; prints the job id
  local name=$1 g=$2 t=$3 m=$4 dep=$5; shift 5
  local d=(); [ "$dep" != - ] && d=(--dependency=afterok:$dep)
  sbatch --parsable -J e22_$name -o $L/%x_%j.out --gres=gpu:$g --time=$t "${d[@]}" \
         --export=ALL,EXP22_MODEL=$m $FV/prag_comparison/exp22_job.sbatch "$@"
}
LRS="0.003 0.01 0.03"

full() {  # full <short> <model> <gpus> <time> <dependency>
  local s=$1 m=$2 g=$3 t=$4 dep=$5
  echo "$s plain: $(sub ${s}_plain $g $t $m $dep plain)"
  echo "$s lora:  $(sub ${s}_lora $g $t $m $dep lora)"
  for lr in $LRS; do echo "$s vec $lr: $(sub ${s}_V$lr $g $t $m $dep vec $lr)"; done
}
smoke_chain() {  # smoke_chain <short> <model> <gpus> <time of full jobs> [check4b job]; gen -> smoke -> full
  local s=$1 m=$2 g=$3 t=$4 chk=${5:-}
  gen=$(sub ${s}_gen $g 04:00:00 $m - gen); echo "$s gen: $gen"
  sp=$(sub ${s}_smoke_plain $g 02:00:00 $m $gen plain smoke)
  sl=$(sub ${s}_smoke_lora $g 02:00:00 $m $gen lora smoke)
  sv=$(sub ${s}_smoke_vec $g 02:00:00 $m $gen vec 0.01 smoke)
  echo "$s smoke: $sp $sl $sv"
  full $s $m $g $t $sp:$sl:$sv${chk:+:$chk}
}

if [ "${1:-}" = fallback ]; then
  smoke_chain 14b qwen3-14b 1 12:00:00  # no 4B dependency: the 4B check has passed by then (see its log)
  exit 0
fi

# 4B: data from experiment 16, prepared here on the login node (no model needed)
EXP22_MODEL=qwen3-4b bash $FV/prag_comparison/exp22_steps.sh gen
p=$(sub 4b_plain 1 04:00:00 qwen3-4b - plain)
l=$(sub 4b_lora 1 06:00:00 qwen3-4b - lora)
v=""; for lr in $LRS; do j=$(sub 4b_V$lr 1 06:00:00 qwen3-4b - vec $lr); v="$v $j"; echo "4b vec $lr: $j"; done
v01=$(echo $v | cut -d' ' -f2)
echo "4b plain: $p  lora: $l"
chk=$(sbatch --parsable -J e22_check4b -o $L/%x_%j.out --partition=cpu-galvani --cpus-per-task=1 --mem=2G \
      --time=00:10:00 --dependency=afterok:$p:$l:$v01 \
      --wrap "$WORK/venvs/q3/bin/python $FV/prag_comparison/exp22_check4b.py $WORK/exp22/qwen3-4b/eval")
echo "4b check: $chk"

smoke_chain 8b qwen3-8b 1 08:00:00 $chk
smoke_chain 32b qwen3-32b 2 16:00:00 $chk
echo "logs: $L ; queue: squeue --me"
