# Shut Windows down 5 minutes after run5.sh finishes (ALL_DONE_RUN5), or at 03:30 at the latest (asked by the user).
deadline=$(date -d "today 03:25" +%s)
while [ ! -f ALL_DONE_RUN5 ] && [ $(date +%s) -lt $deadline ]; do sleep 60; done
echo "$(date): shutting down (ALL_DONE_RUN5: $(test -f ALL_DONE_RUN5 && echo yes || echo no))" >> shutdown_watch.log
/mnt/c/Windows/System32/shutdown.exe /s /t 300 /c "Research runs finished"
