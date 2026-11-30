#!/bin/bash
# Experiment 20, pilot: centres the vectors' learning-rate grid before it is fixed. First 20 PopQA questions (60
# passages; part of the tuning set, no test question), vectors on all layers, one run per learning rate with snapshots.
# Usage: bash exp20_pilot.sh <recipe: own | prag> "<learning rates>" "<epochs>"
R=$1; O=~/exp20/pilot
for LR in $2; do
  N=${R}_lr$LR${TAG}
  $PY exp20_train.py --data popqa:0:20 --arm vectors --recipe $R --layers all --lr $LR --snaps $3 --out $O/items/$N 2>&1 | grep --line-buffered -v -i warn | tail -4
  for EP in $3; do
    $PY exp20_eval.py --data popqa:0:20 --arm vectors --store $O/items/$N/ep$EP --out $O/eval/${N}_ep$EP.json 2>&1 | grep --line-buffered -v -i warn | tail -3
  done
done
