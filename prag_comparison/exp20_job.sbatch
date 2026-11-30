#!/bin/bash
#SBATCH --job-name=exp20
#SBATCH --partition=day
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/exp20/logs/%x_%j.out
# Experiment 20: runs one command line on an A4000. Usage: sbatch -J <name> [--time=...] exp20_job.sbatch "<command>"
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PY=~/venvs/prag/bin/python
cd ~/prag_ext
echo "$(date) job $SLURM_JOB_ID on $(hostname): $1"; md5sum ~/prag_ext/exp20_*.py; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
s=$(date +%s); bash -c "$1"; rc=$?
echo "$(date) rc=$rc after $(( $(date +%s) - s )) s"; exit $rc
