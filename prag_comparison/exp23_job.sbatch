#!/bin/bash
#SBATCH --partition=a100-galvani
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:2
#SBATCH --time=03:00:00
#SBATCH -J e23_32b
# Experiment 23: Qwen3-32B answers experiment 22's questions again without the trailing blank of the prompt, with the
# stored LoRAs and vectors of experiment 22 (nothing is trained). Five passes, each skipped if its file exists.
#   mkdir -p $WORK/exp23/logs && sbatch -o $WORK/exp23/logs/%x_%j.out ~/function_vectors/prag_comparison/exp23_job.sbatch
set -uo pipefail
export EXP22_MODEL=qwen3-32b HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
FV=$HOME/function_vectors
R="$WORK/venvs/q3/bin/python $FV/prag_comparison/exp23_run.py"
I=$WORK/exp22/$EXP22_MODEL/items
O=$WORK/exp23/$EXP22_MODEL/eval; mkdir -p $O
echo "$(date) job $SLURM_JOB_ID on $(hostname)"
md5sum $FV/prag_comparison/exp2[023]_*.py
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
for d in L_lr0.0003/ep5 V_lr0.01/ep20 V_lr0.03/ep20; do [ -e $I/$d ] || { echo "missing stored items: $I/$d"; exit 2; }; done
s=$(date +%s); rc=0
run() { local out=$1; shift; [ -f $out ] && { echo "done: $out"; return; }; $R "$@" --out $out || rc=1; echo "$(date) $(( $(date +%s) - s )) s"; }
run $O/ceiling.json        ceiling --data wiki2026
run $O/none.json           eval --data wiki2026 --arm none
run $O/L_lr0.0003_ep5.json eval --data wiki2026 --arm lora    --store $I/L_lr0.0003/ep5 --conds oracle
run $O/V_lr0.01_ep20.json  eval --data wiki2026 --arm vectors --store $I/V_lr0.01/ep20  --conds oracle
run $O/V_lr0.03_ep20.json  eval --data wiki2026 --arm vectors --store $I/V_lr0.03/ep20  --conds oracle
echo "$(date) rc=$rc after $(( $(date +%s) - s )) s"
exit $rc
