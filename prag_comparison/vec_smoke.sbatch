#!/bin/bash
#SBATCH --job-name=vec_smoke
#SBATCH --partition=day
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
# Vectors on the first 40 ComplexWebQuestions questions at four learning rates: does it run, which range learns?
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
cd ~/PRAG
for lr in 0.001 0.003 0.01 0.03; do
  ~/venvs/prag/bin/python ~/prag_ext/vectors.py --dataset=complexwebquestions --sample=40 --num_train_epochs=1 \
    --learning_rate=$lr --max_new_tokens=20 --layers 18 20 22 23 24 25 26 27 --tag=smoke_lr$lr 2>&1 | grep -v -i "warn"
done
