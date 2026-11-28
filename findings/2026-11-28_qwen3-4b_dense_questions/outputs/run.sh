# Experiment 18: dense, reworded generated questions; vectors, small LoRA and full LoRA on equal data.
# Unattended queue (resumable: finished steps are skipped on a restart): no step waits for input, a failed run doesn't stop the next one, no shutdown at the end.
cd ~/research-project/function_vectors/src
export HF_HUB_OFFLINE=1
PY=../../venvs/fv/bin/python
R=../results/exp18
D=../dataset_files/knowledge/wiki2026
L8="24 26 29 31 32 33 34 35"
md5sum augment_documents_dense.py augment_documents_prag.py learn_document_intervention.py learn_document_lora.py document_data.py filter_wiki2026_questions.py > $R/code.md5
run() { name=$1; shift; if [ -s $R/$name/summary.json ]; then echo "$name already done, skipped" >> $R/timings.txt; return; fi; mkdir -p $R/$name; s=$(date +%s); echo "$name start $(date)" >> $R/timings.txt; $PY "$@" --save_path $R/$name > $R/$name/run.log 2>&1; echo "$name exit $? $(( $(date +%s) - s )) s" >> $R/timings.txt; }

# 0. data: dense pairs for all 10 documents (held-out facts' answers removed)
if [ -s $R/dense_augmented.json ]; then echo "augment already done, skipped" >> $R/timings.txt; else
s=$(date +%s)
$PY augment_documents_dense.py --out dense_augmented.json --batch_size 8 > $R/augment.log 2>&1
echo "augment exit $? $(( $(date +%s) - s )) s" >> $R/timings.txt
fi
if [ ! -s $D/dense_augmented.json ]; then echo "no data, stopping" >> $R/timings.txt; touch $R/ALL_DONE; exit 1; fi
[ -s $R/dense_augmented.json ] || cp $D/dense_augmented.json $R/dense_augmented.json

COMMON="--augmented dense_augmented.json --contrast_weight 1"
# 1. vectors: 8 layer vectors at every position, as vec_prag_layers8_all of exp 17
run vec_dense_layers8_all  learn_document_intervention.py --questions filtered_v2.json --fast --early_stop --train_batch_size 32 \
    --mode layers --layers $L8 --position all --train_source prag $COMMON --steps 200
# 2. small LoRA: rank 1 on down_proj of the vectors' 8 layers, at two learning rates (not tested beforehand)
for LR in 1e-3 3e-4; do
run lora_dense_small_lr${LR}_c1 learn_document_lora.py --data prag_qa $COMMON --epochs 2 --lr $LR --eval_formats qa \
    --rank 1 --target_modules down_proj --layers $L8
done
# 3. full LoRA: rank 2 on gate/up/down of all layers, as lora_pragqa_c1 of exp 17
run lora_dense_c1          learn_document_lora.py --data prag_qa $COMMON --epochs 2 --lr 3e-4 --eval_formats qa
touch $R/ALL_DONE
