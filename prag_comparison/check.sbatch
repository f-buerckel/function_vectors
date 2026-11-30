#!/bin/bash
#SBATCH --job-name=prag_check
#SBATCH --partition=day
#SBATCH --time=0:15:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
cd ~/PRAG
~/venvs/prag/bin/python ~/prag_ext/check_nopad.py 2>&1 | tail -4
