#!/bin/bash
#SBATCH --job-name=aug_wiki
#SBATCH --partition=day
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
cd ~/PRAG/src; md5sum ~/prag_ext/augment_wiki2026.py
~/venvs/prag/bin/python ~/prag_ext/augment_wiki2026.py ~/prag_ext/wiki2026_questions.json 2>&1 | grep -v -i warn
