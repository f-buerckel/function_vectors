#!/bin/bash
#SBATCH --job-name=prag_worker
#SBATCH --partition=day
#SBATCH --time=23:50:00
#SBATCH --gres=gpu:A4000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --output=/home/stud108/PRAG/logs/%x_%j.out
# Work queue (the student QOS allows only 8 submitted jobs, fewer than the runs): tasks are bash scripts in
# ~/prag_queue/pending, run in name order. A task may start with a line "# needs: <bash condition>"; it waits until the
# condition holds. A worker claims a task by moving it to running/ (atomic rename), then moves it to done/ or failed/.
# Workers submit further workers while runnable tasks outnumber them (at most 6 workers, 8 jobs in all) and start no
# new task after 16 hours (tasks take up to about 4 hours; the job limit is 24).
Q=~/prag_queue; mkdir -p $Q/pending $Q/running $Q/done $Q/failed $Q/logs
START=$(date +%s); ME=$SLURM_JOB_ID
runnable() {  # pending tasks whose condition holds
  for t in $(ls $Q/pending | sort); do
    c=$(sed -n 's/^# needs: //p' $Q/pending/$t 2>/dev/null | head -1)
    if [ -z "$c" ] || bash -c "$c" >/dev/null 2>&1; then echo $t; fi
  done
}
spawn() {
  n_w=$(squeue -u $USER -h -n prag_worker | wc -l); n_all=$(squeue -u $USER -h | wc -l); n_r=$(runnable | wc -l)
  if [ $n_all -lt 8 ] && [ $n_w -lt 6 ] && [ $n_r -gt $(( n_w - 1 )) ]; then
    :  # sbatch is not allowed on compute nodes (permission denied); workers are submitted from the login node
  fi
}
echo "$(date) worker $ME on $(hostname)"
while [ $(( $(date +%s) - START )) -lt $(( 16 * 3600 )) ]; do
  task=""
  for t in $(runnable); do
    if mv $Q/pending/$t $Q/running/$t 2>/dev/null; then task=$t; break; fi
  done
  spawn
  if [ -z "$task" ]; then
    if [ -z "$(ls $Q/pending)" ]; then echo "$(date) queue empty, exiting"; exit 0; fi
    sleep 300; continue   # tasks wait for a condition
  fi
  echo "$(date) start $task"; s=$(date +%s)
  echo "worker $ME on $(hostname), $(date)" > $Q/logs/$task.log
  bash $Q/running/$task >> $Q/logs/$task.log 2>&1; rc=$?
  if [ $rc = 0 ]; then mv $Q/running/$task $Q/done/$task; else mv $Q/running/$task $Q/failed/$task; fi
  echo "$(date) end $task rc=$rc $(( $(date +%s) - s )) s"
done
echo "$(date) 16 hours reached"; spawn
