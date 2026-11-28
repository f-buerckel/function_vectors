cd ~/research-project/function_vectors/src
export HF_HUB_OFFLINE=1
PY=../../venvs/fv/bin/python
R=../results/exp17/smoke
L8="--mode layers --layers 24 26 29 31 32 33 34 35"
t() { name=$1; shift; s=$(date +%s); "$@" --save_path $R/$name > $R/$name.log 2>&1; echo "$name exit $? $(( $(date +%s) - s )) s" >> $R/timings.txt; }
t vec  $PY learn_document_intervention.py --questions filtered_v2.json --fast --early_stop --contrast_weight 1 $L8 --position all --train_source prag --train_batch_size 16 --max_docs 1
t lorac $PY learn_document_lora.py --data prag --contrast_weight 1 --max_docs 1
t loraqa $PY learn_document_lora.py --data prag_qa --contrast_weight 1 --epochs 3 --eval_formats qa --max_docs 1
touch $R/DONE
