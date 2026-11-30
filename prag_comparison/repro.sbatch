#!/bin/bash
#SBATCH --job-name=prag_repro
#SBATCH --partition=day
#SBATCH --time=8:00:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
# PRAG reproduction with the official code (commit 43d7e14) and the paper's settings from configs/<dataset>_<model>.sh.
# Usage: sbatch repro.sbatch <dataset> <epochs> <max_new_tokens> <steps: any of encode icl prag combine> [--with_cot]
# Optional environment: DATA_TYPE=<subset> (one subset of 2wikimultihopqa/hotpotqa), PRAG_GRAD_CKPT=1 (gradient
# checkpointing in training; identical weights, see check_ckpt.py).
# Training goes through encode_nopad.py (padding to the longest example; see check_nopad.py).
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
PY=~/venvs/prag/bin/python
DS=$1; EP=$2; MNT=$3; STEPS=$4; COT=$5
cd ~/PRAG
echo "$(date) job $SLURM_JOB_ID on $(hostname): $DS epochs=$EP max_new_tokens=$MNT steps='$STEPS' $COT data_type=$DATA_TYPE grad_ckpt=$PRAG_GRAD_CKPT; PRAG $(git rev-parse HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
md5sum ~/prag_ext/encode_nopad.py
A="--model_name=qwen2.5-1.5b-instruct --dataset=$DS --sample=300 --num_train_epochs=$EP --learning_rate=0.0003 --lora_rank=2 --lora_alpha=32 $COT ${DATA_TYPE:+--data_type=$DATA_TYPE}"
for step in $STEPS; do
    s=$(date +%s)
    if [ $step = encode ]; then $PY ~/prag_ext/encode_nopad.py $A --per_device_train_batch_size=1
    else $PY src/inference.py $A --max_new_tokens=$MNT --inference_method=$step; fi
    echo "$step exit $? $(( $(date +%s) - s )) s $(date)"
done
find output -path "*$DS*" -name result.txt | sort | while read f; do echo "== $f"; head -4 "$f"; done
