#!/bin/bash
#SBATCH --partition=a100-galvani
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
# Experiment 22: one job = one call of exp22_steps.sh. GPUs, time and model are set by exp22_submit.sh:
#   sbatch -J <name> --gres=gpu:<n> --time=<t> --export=ALL,EXP22_MODEL=<model> exp22_job.sbatch <step> [args]
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
echo "$(date) job $SLURM_JOB_ID on $(hostname): EXP22_MODEL=$EXP22_MODEL $*"
md5sum $HOME/function_vectors/prag_comparison/exp2[02]_*.py
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
s=$(date +%s)
bash $HOME/function_vectors/prag_comparison/exp22_steps.sh "$@"; rc=$?
echo "$(date) rc=$rc after $(( $(date +%s) - s )) s"
exit $rc
