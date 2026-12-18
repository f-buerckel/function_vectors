#!/bin/bash
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
# Experiment 29: one job = one call of exp29_steps.sh (submitted by exp29_submit.sh).
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "$(date) job $SLURM_JOB_ID on $(hostname): $*"
md5sum $HOME/function_vectors/prag_comparison/exp29_* $HOME/function_vectors/dataset_files/knowledge/wiki2026/exp29/sets.json
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
s=$(date +%s)
bash $HOME/function_vectors/prag_comparison/exp29_steps.sh "$@"; rc=$?
echo "$(date) rc=$rc after $(( $(date +%s) - s )) s"
exit $rc
