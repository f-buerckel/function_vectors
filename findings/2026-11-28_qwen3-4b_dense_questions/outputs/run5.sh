# Experiment 18, fourth queue (run5.sh), started after run4.sh. In run4.sh the vector run ran out of memory twice on
# the 4th document (d026, whose 6 contrast documents have ~1,900 generated questions): the cache and reference outputs
# of all other-document questions were kept on the GPU. Now --other_on_the_fly computes them for each step's 24 sampled
# questions only (same loss). A one-document smoke test of that path runs first.
# History (run.sh, run3.sh, run4.sh):
# - vec_dense_layers8_all ran out of memory building the contrast cache; PrefixCache now runs in chunks.
# - lora_dense_c1 hung on the 6th document (log unchanged for 3.5 h) and was stopped.
# - Cause of the hangs: the output head over all positions of a batch hangs the GPU on some shapes (e.g. 32 x 89
#   tokens). The vector evaluation and the LoRA training now apply it only where needed (same results).
# - Faster vector evaluation: generation stops once every answer's first line is complete (same answers), and the own
#   training pairs are evaluated in their original wording only (--eval_train_original_only).
# Watchdog: a run whose log hasn't changed for 60 min  is killed and retried once. No shutdown at the end.
cd ~/research-project/function_vectors/src
R=../results/exp18
until [ -e $R/ALL_DONE_RUN4 ]; do sleep 60; done  # run4.sh's full LoRA still on the GPU
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=../../venvs/fv/bin/python
R=../results/exp18
L8="24 26 29 31 32 33 34 35"
md5sum augment_documents_dense.py learn_document_intervention.py learn_knowledge_intervention.py learn_document_lora.py document_data.py > $R/code_run5.md5
COMMON="--augmented dense_augmented.json --contrast_weight 1"

attempt() {  # attempt <name> <args...>: 0 if the run finished, 1 if it failed or was killed by the watchdog
    name=$1; shift
    mkdir -p $R/$name
    $PY "$@" --save_path $R/$name > $R/$name/run.log 2>&1 &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
        sleep 60
        if [ $(( $(date +%s) - $(stat -c %Y $R/$name/run.log) )) -gt 3600 ]; then
            echo "$name: log unchanged for 60 min, killed $(date)" >> $R/timings.txt
            kill $pid; sleep 10; kill -9 $pid 2>/dev/null
            return 1
        fi
    done
    wait $pid
}

run() {
    name=$1; shift
    if [ -s $R/$name/summary.json ]; then echo "$name already done, skipped" >> $R/timings.txt; return; fi
    for try in 1 2; do
        s=$(date +%s); echo "$name start (try $try) $(date)" >> $R/timings.txt
        attempt $name "$@"; code=$?
        echo "$name exit $code $(( $(date +%s) - s )) s" >> $R/timings.txt
        [ $code -eq 0 ] && return
        [ -d $R/$name ] && mv $R/$name $R/${name}_failed_try$try
    done
}

mkdir -p $R/smoke/vec_fly
echo "smoke vec_fly start $(date)" >> $R/timings.txt
$PY learn_document_intervention.py --questions filtered_v2.json --fast --train_batch_size 32 --mode layers --layers $L8 \
    --position all --train_source prag $COMMON --steps 5 --max_docs 1 --eval_train_original_only --other_on_the_fly \
    --save_path $R/smoke/vec_fly > $R/smoke/vec_fly/run.log 2>&1
echo "smoke vec_fly exit $? $(date)" >> $R/timings.txt
run vec_dense_layers8_all  learn_document_intervention.py --questions filtered_v2.json --fast --early_stop --train_batch_size 32 \
    --mode layers --layers $L8 --position all --train_source prag $COMMON --steps 200 --eval_train_original_only --other_on_the_fly
run lora_dense_c1          learn_document_lora.py --data prag_qa $COMMON --epochs 2 --lr 3e-4 --eval_formats qa
touch $R/ALL_DONE_RUN5
