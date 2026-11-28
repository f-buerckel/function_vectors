while [ ! -f smoke/DONE ]; do sleep 10; done
echo "$(date) main queue started" > runner.log
bash run.sh >> runner.log 2>&1
echo "$(date) main queue finished" >> runner.log
