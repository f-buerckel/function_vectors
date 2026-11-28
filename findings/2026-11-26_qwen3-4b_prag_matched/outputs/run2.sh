cd ~/research-project/function_vectors/src
export HF_HUB_OFFLINE=1
PY=../../venvs/fv/bin/python
R=../results/exp17
lora() { name=$1; shift; mkdir -p $R/$name; s=$(date +%s); $PY learn_document_lora.py "$@" --save_path $R/$name > $R/$name/run.log 2>&1; echo "$name exit $? $(( $(date +%s) - s )) s" >> $R/timings.txt; }
# Restart after lora_pragqa_c1 at lr 1e-3 diverged (see run.sh). The small LoRA is left out for time.
# 2. LoRA on the same data, format, loss and contrast as vec_prag_layers8_all, at PRAG's learning rate 3e-4
lora lora_pragqa_c1           --data prag_qa --contrast_weight 1 --epochs 5 --eval_formats qa
# 3. PRAG LoRA with contrast (failed in exp 16); qa evaluation only, for time
lora lora_prag_c1             --data prag --contrast_weight 1 --eval_formats qa
touch $R/ALL_DONE
