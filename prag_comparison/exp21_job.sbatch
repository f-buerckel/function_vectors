#!/bin/bash
#SBATCH --job-name=exp21
#SBATCH --partition=day
#SBATCH --time=04:00:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/exp21/logs/%x_%j.out
# Experiment 21: runs one command line on an A4000. Usage: sbatch -J <name> [--time=...] exp21_job.sbatch "<command>"
# $R = python exp21_run.py in the Qwen3 environment.
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export R="$HOME/venvs/q3/bin/python $HOME/prag_ext/exp21_run.py"
cd ~/prag_ext
echo "$(date) job $SLURM_JOB_ID on $(hostname): $1"; md5sum ~/prag_ext/exp2[01]_*.py; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
s=$(date +%s); bash -c "set -e -o pipefail; $1"; rc=$?
echo "$(date) rc=$rc after $(( $(date +%s) - s )) s"; exit $rc
