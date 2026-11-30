#!/bin/bash
#SBATCH --job-name=wiki_paper
#SBATCH --partition=day
#SBATCH --time=10:00:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
# wiki2026 with PRAG at the paper's PopQA settings (direct answers, 2 epochs, 20 new tokens): standard RAG, PRAG,
# combined, then the two controls (unchanged model without passages; LoRAs of another question).
bash ~/prag_ext/repro.sbatch wiki2026 2 20 "encode icl prag combine"
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
cd ~/PRAG && ~/venvs/prag/bin/python ~/prag_ext/control.py --dataset=wiki2026 --num_train_epochs=2 --max_new_tokens=20 2>&1 | grep "^=="
