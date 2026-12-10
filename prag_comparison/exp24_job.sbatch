#!/bin/bash
#SBATCH --job-name=e24_pisco
#SBATCH --partition=a100-galvani,a100-fat-galvani,a100-preemptable-galvani
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=01:30:00
# Experiment 24: PISCO on wiki2026. First 8 questions with every arm (a few minutes; stops the job if anything
# breaks), then all 299. Finished arms are skipped, so the job can be resubmitted unchanged.
# Submit:  sbatch -o $WORK/exp24/logs/%x_%j.out ~/function_vectors/prag_comparison/exp24_job.sbatch
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=$WORK/venvs/q3/bin/python; S=$HOME/function_vectors/prag_comparison/exp24_pisco.py
echo "$(date) job $SLURM_JOB_ID on $(hostname)"; md5sum $S; git -C $HOME/function_vectors rev-parse HEAD 2>/dev/null
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
s=$(date +%s)
set -e -o pipefail
rm -rf $WORK/exp24/smoke
$PY $S --out $WORK/exp24/smoke --limit 8
$PY $S --out $WORK/exp24
echo "$(date) rc=0 after $(( $(date +%s) - s )) s"
