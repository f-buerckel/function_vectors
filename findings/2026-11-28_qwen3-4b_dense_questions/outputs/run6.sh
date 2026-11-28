# Experiment 18, fifth queue (run6.sh): the vector run only.
# run5.sh: the vector run passed d026 (the per-step contrast works, no non-finite references) but ran out of memory on
# d031, whose longest generated answer has 68 tokens: the own-pair logits of a batch of 32 are 32 x 68 x 151,936 x 4 B
# = 1.23 GiB. With --train_batch_size 8 the worst case is 0.33 GB, below d002's 0.58 GB that fit (same gradient: the loss
# is summed over the chunks). The full LoRA hung twice right after d031's training (the same place as in run.sh).
# Watchdog: a run whose log hasn't changed for 60 min is killed and retried once. No shutdown at the end.
cd ~/research-project/function_vectors/src
export HF_HUB_OFFLINE=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
PY=../../venvs/fv/bin/python
R=../results/exp18
L8="24 26 29 31 32 33 34 35"
md5sum augment_documents_dense.py learn_document_intervention.py learn_knowledge_intervention.py learn_document_lora.py document_data.py > $R/code_run6.md5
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
        [ -d $R/$name ] && mv $R/$name $R/${name}_run6_failed_try$try
    done
}

[ -d $R/vec_dense_layers8_all ] && mv $R/vec_dense_layers8_all $R/vec_dense_layers8_all_run5_shutdown
run vec_dense_layers8_all  learn_document_intervention.py --questions filtered_v2.json --fast --early_stop --train_batch_size 8 \
    --mode layers --layers $L8 --position all --train_source prag $COMMON --steps 200 --eval_train_original_only --other_on_the_fly
touch $R/ALL_DONE_RUN6
