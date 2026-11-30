#!/bin/bash
#SBATCH --job-name=control
#SBATCH --partition=day
#SBATCH --time=8:00:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
cd ~/PRAG; md5sum ~/prag_ext/control.py
P="$HOME/venvs/prag/bin/python $HOME/prag_ext/control.py"
$P --dataset=popqa --num_train_epochs=2 --max_new_tokens=20 2>&1 | grep "^=="
$P --dataset=complexwebquestions --num_train_epochs=1 --max_new_tokens=20 2>&1 | grep "^=="
$P --dataset=2wikimultihopqa --data_type=comparison --num_train_epochs=1 --max_new_tokens=128 --with_cot 2>&1 | grep "^=="
$P --dataset=2wikimultihopqa --data_type=compositional --num_train_epochs=1 --max_new_tokens=128 --with_cot 2>&1 | grep "^=="
