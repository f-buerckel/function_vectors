#!/bin/bash
#SBATCH --job-name=final
#SBATCH --partition=day
#SBATCH --time=20:00:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
# One arm on one dataset with one setting (the one chosen on ComplexWebQuestions).
# Usage: sbatch final.sbatch <arm: lora | small_lora | vectors> <dataset> <lr> <epochs> <max_new_tokens> <seed> [--with_cot]
# Environment: DATA_TYPE=<subset>. Seed 42 = encode.py's own (LoRA starting weights in ~/PRAG); other seeds create their
# starting weights with make_base.py under ~/PRAG_seed<seed> (PRAG_ROOT). Vectors start at zero (no seed).
# LoRA files are deleted after scoring, unless they existed before this job (the paper-setting runs).
export HF_HOME=~/hf_cache HF_HUB_OFFLINE=1
PY=~/venvs/prag/bin/python
ARM=$1; DS=$2; LR=$3; EP=$4; MNT=$5; SEED=$6; COT=$7
[ -n "$COT" ] && export PRAG_GRAD_CKPT=1
[ "$SEED" != 42 ] && export PRAG_ROOT=~/PRAG_seed$SEED
ROOT=${PRAG_ROOT:-$HOME/PRAG}
DT=${DATA_TYPE:+--data_type=$DATA_TYPE}
cd ~/PRAG
echo "$(date) job $SLURM_JOB_ID on $(hostname): arm=$ARM $DS $DATA_TYPE lr=$LR epochs=$EP seed=$SEED $COT root=$ROOT; PRAG $(git rev-parse HEAD)"; md5sum ~/prag_ext/*.py
if [ $ARM = vectors ]; then
  $PY ~/prag_ext/vectors.py --dataset=$DS $DT --sample=300 --num_train_epochs=$EP --learning_rate=$LR --max_new_tokens=$MNT \
      --layers 18 20 22 23 24 25 26 27 $COT 2>&1 | grep -v -i "warn"
  exit
fi
case $ARM in lora) R=2; AL=32;; small_lora) R=1; AL=16;; esac
[ "$SEED" != 42 ] && $PY ~/prag_ext/make_base.py --arm $ARM --seed $SEED
C=$([ -n "$COT" ] && echo cot || echo direct)
D="qwen2.5-1.5b-instruct/rank=${R}_alpha=${AL}/$DS/lr=${LR}_epoch=${EP}_$C"
# only this subset's LoRAs: two subsets of one dataset run at the same time and share $D (a whole-$D delete broke
# a parallel run on 2026-11-29)
SUB=$ROOT/offline/$D/aug_model=qwen2.5-1.5b-instruct/${DATA_TYPE:-total}
PRE=$([ -d $SUB ] && echo yes)
A="--model_name=qwen2.5-1.5b-instruct --dataset=$DS $DT --sample=300 --num_train_epochs=$EP --learning_rate=$LR --lora_rank=$R --lora_alpha=$AL $COT"
s=$(date +%s); $PY ~/prag_ext/encode_nopad.py $A --per_device_train_batch_size=1 2>&1 | grep -v -i "warn" | tail -2; echo "encode $(( $(date +%s) - s )) s"
$PY ~/prag_ext/cmp_adapters.py $(find $ROOT/offline/$D -name adapter_model.safetensors | head -1)
for m in prag combine; do s=$(date +%s); $PY src/inference.py $A --max_new_tokens=$MNT --inference_method=$m 2>&1 | grep -v -i "warn" | tail -1; echo "$m $(( $(date +%s) - s )) s"; done
for f in $(find $ROOT/output/$D -path "*/${DATA_TYPE:-total}/*" -name result.txt); do echo "== $f"; head -4 $f; done
[ -z "$PRE" ] && rm -rf $SUB && echo "deleted LoRAs $SUB"
