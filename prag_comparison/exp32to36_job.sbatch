#!/bin/bash
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
# Experiments 32-36: one job = one call of exp32to36_steps.sh (submitted by exp32to36_submit.sh).
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "$(date) job $SLURM_JOB_ID on $(hostname): $*"
S=$HOME/function_vectors/prag_comparison
md5sum $S/exp2[0236]*.py $S/exp27_common.py $S/exp28_* $S/exp30_* $S/exp3[2-6]*; git -C $HOME/function_vectors rev-parse HEAD
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
s=$(date +%s)
bash $S/exp32to36_steps.sh "$@"; rc=$?
echo "$(date) rc=$rc after $(( $(date +%s) - s )) s"
exit $rc
