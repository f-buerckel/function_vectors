cd ~/research-project/function_vectors/src
export HF_HUB_OFFLINE=1
PY=../../venvs/fv/bin/python
R=../results/exp17
L8="--mode layers --layers 24 26 29 31 32 33 34 35"
vec() { name=$1; shift; mkdir -p $R/$name; s=$(date +%s); $PY learn_document_intervention.py --questions filtered_v2.json --fast --early_stop --contrast_weight 1 --train_batch_size 16 "$@" --save_path $R/$name > $R/$name/run.log 2>&1; echo "$name exit $? $(( $(date +%s) - s )) s" >> $R/timings.txt; }
lora() { name=$1; shift; mkdir -p $R/$name; s=$(date +%s); $PY learn_document_lora.py "$@" --save_path $R/$name > $R/$name/run.log 2>&1; echo "$name exit $? $(( $(date +%s) - s )) s" >> $R/timings.txt; }
# 1. vectors on the generated pairs (failed in exp 16)
vec  vec_prag_layers8_all     $L8 --position all --train_source prag
# 2. LoRA on exactly the same data, format, loss and contrast as 1
lora lora_pragqa_c1           --data prag_qa --contrast_weight 1 --epochs 5 --lr 1e-3 --eval_formats qa
# 3. PRAG LoRA with contrast (failed in exp 16)
lora lora_prag_c1             --data prag --contrast_weight 1
# 4. smaller LoRA (rank 1, down_proj, the vectors' 8 layers) on the same data as 1 and 2
lora lora_pragqa_small_c1     --data prag_qa --contrast_weight 1 --epochs 5 --lr 1e-3 --eval_formats qa --rank 1 --target_modules down_proj --layers 24 26 29 31 32 33 34 35
touch $R/ALL_DONE
