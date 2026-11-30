#!/bin/bash
#SBATCH --job-name=prag_smoke2
#SBATCH --partition=test
#SBATCH --time=0:15:00
#SBATCH --gres=gpu:2080ti:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
# Smoke test: PRAG official code (commit 43d7e14), Qwen2.5-1.5B, PopQA, first 5 questions, paper settings.
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
PY=~/venvs/prag/bin/python
cd ~/PRAG
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY -c "import torch;print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
A="--model_name=qwen2.5-1.5b-instruct --dataset=popqa --sample=5 --num_train_epochs=2 --learning_rate=0.0003 --lora_rank=2 --lora_alpha=32"
s=$(date +%s)
$PY ~/prag_ext/encode_nopad.py $A --per_device_train_batch_size=1
echo "encode: $(( $(date +%s) - s )) s for 15 passage LoRAs"
nvidia-smi --query-gpu=memory.used --format=csv
for m in icl prag combine; do s=$(date +%s); $PY src/inference.py $A --max_new_tokens=20 --inference_method=$m; echo "inference $m: $(( $(date +%s) - s )) s"; done
find output -name result.txt | while read f; do echo "== $f"; head -4 "$f"; done
du -sh offline; $PY ~/prag_ext/check_nopad.py 2>&1 | tail -1
