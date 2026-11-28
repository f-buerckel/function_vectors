# Shut Windows down 5 minutes after the queue finishes (ALL_DONE), or at 15:15 at the latest (GPU budget of about 4 hours from 11:20).
deadline=$(date -d "today 15:15" +%s)
while [ ! -f ALL_DONE ] && [ $(date +%s) -lt $deadline ]; do sleep 60; done
echo "$(date): shutting down (ALL_DONE: $(test -f ALL_DONE && echo yes || echo no))" >> shutdown_watch.log
/mnt/c/Windows/System32/shutdown.exe /s /t 300 /c "Research runs finished"
