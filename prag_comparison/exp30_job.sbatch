#!/bin/bash
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
# Experiment 30: one job = one call of exp30_steps.sh (submitted by exp30_submit.sh).
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "$(date) job $SLURM_JOB_ID on $(hostname): $*"
md5sum $HOME/function_vectors/prag_comparison/exp2[0236]*.py $HOME/function_vectors/prag_comparison/exp27_common.py $HOME/function_vectors/prag_comparison/exp27_teacher.py $HOME/function_vectors/prag_comparison/exp28_* $HOME/function_vectors/prag_comparison/exp30_*
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
s=$(date +%s)
bash $HOME/function_vectors/prag_comparison/exp30_steps.sh "$@"; rc=$?
echo "$(date) rc=$rc after $(( $(date +%s) - s )) s"
exit $rc
