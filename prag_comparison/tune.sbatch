#!/bin/bash
#SBATCH --job-name=tune
#SBATCH --partition=day
#SBATCH --time=20:00:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
# Tuning on ComplexWebQuestions (first 300 questions, as the paper), one arm, several settings in sequence.
# Usage: sbatch tune.sbatch <arm: lora | small_lora | vectors> "<lr>:<epochs> <lr>:<epochs> ..."
# lora = PRAG's LoRA (rank 2, alpha 32), small_lora = rank 1, alpha 16 on 8 layers (make_small_lora_base.py), both
# through the official encode/inference code; vectors = vectors.py. LoRA files are deleted after scoring.
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
PY=~/venvs/prag/bin/python
ARM=$1; DS=complexwebquestions
cd ~/PRAG
echo "$(date) job $SLURM_JOB_ID on $(hostname): arm=$ARM settings='$2'; PRAG $(git rev-parse HEAD)"; md5sum ~/prag_ext/*.py
case $ARM in lora) R=2; AL=32;; small_lora) R=1; AL=16;; esac
if [ $ARM = small_lora ] && [ ! -d offline/qwen2.5-1.5b-instruct/rank=1_alpha=16/base_weight ]; then $PY ~/prag_ext/make_small_lora_base.py; fi
for S in $2; do
  LR=${S%%:*}; EP=${S##*:}; s=$(date +%s)
  if [ $ARM = vectors ]; then
    $PY ~/prag_ext/vectors.py --dataset=$DS --sample=300 --num_train_epochs=$EP --learning_rate=$LR --max_new_tokens=20 \
        --layers 18 20 22 23 24 25 26 27 2>&1 | grep -v -i "warn"
  else
    A="--model_name=qwen2.5-1.5b-instruct --dataset=$DS --sample=300 --num_train_epochs=$EP --learning_rate=$LR --lora_rank=$R --lora_alpha=$AL"
    D="qwen2.5-1.5b-instruct/rank=${R}_alpha=${AL}/$DS/lr=${LR}_epoch=${EP}_direct"
    $PY ~/prag_ext/encode_nopad.py $A --per_device_train_batch_size=1 2>&1 | grep -v -i "warn" | tail -3
    $PY ~/prag_ext/cmp_adapters.py offline/$D/aug_model=qwen2.5-1.5b-instruct/total/data_299/passage_2/adapter_model.safetensors
    for m in prag combine; do $PY src/inference.py $A --max_new_tokens=20 --inference_method=$m 2>&1 | grep -v -i "warn" | tail -1; done
    for m in prag combine; do echo "== $ARM lr=$LR epochs=$EP $m: $(head -2 output/$D/aug_model=qwen2.5-1.5b-instruct/$m/total/result.txt | tr '\n' ' ')"; done
    rm -rf offline/$D
  fi
  echo "setting $S done in $(( $(date +%s) - s )) s"
done
