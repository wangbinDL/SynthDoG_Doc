#!/bin/bash
# Long-lived CPU worker of the 2M run: runs the job scripts a driver (run_waves.sh) drops into its queue, one at a time.
#   <queue>/<name>/todo/<job>.sh  ->  run/  ->  done/<job>.{sh,log,rc}   (the .rc file is written last)
#   HEARTBEAT: epoch seconds, rewritten every 20 s (a driver treats > 5 min as a lost worker)
#   KILL: kills the running job's whole process group (failure injection; the job ends with rc 137)
#   STOP: the loop ends after the running job
# usage (rlaunch entry, in tmux on the workspace): worker_loop.sh <name> [queue root]
set -u
NAME=${1:?name}; QROOT=${2:-/data/synthdog-doc/scale-2m/queue}
Q=$QROOT/$NAME
mkdir -p $Q/todo $Q/run $Q/done
if [ -z "${NO_JFS:-}" ]; then                             # NO_JFS=1: local test of the queue mechanics
  for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
  mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted on $(hostname)" | tee -a $Q/worker.log; exit 3; }
fi
rm -f $Q/KILL $Q/STOP
echo "WORKER_START $NAME host $(hostname) cpus $(nproc --all) user $(id -un) $(date)" | tee -a $Q/worker.log
( while true; do date +%s > $Q/HEARTBEAT; sleep 20; done ) &
HB=$!
trap 'kill $HB 2>/dev/null' EXIT
while [ ! -e $Q/STOP ]; do
  j=$(ls $Q/todo/ 2>/dev/null | grep '\.sh$' | sort | head -n 1)
  if [ -z "$j" ]; then sleep 5; continue; fi
  b=${j%.sh}
  mv $Q/todo/$j $Q/run/$j 2>/dev/null || continue
  echo "JOB_START $b $(date)" >> $Q/worker.log
  rm -f $Q/KILL                                          # a KILL left from before this job does not apply to it
  setsid bash $Q/run/$j > $Q/run/$b.log 2>&1 &          # own process group: KILL takes the job and all its children
  pid=$!
  while kill -0 $pid 2>/dev/null; do
    if [ -e $Q/KILL ]; then
      rm -f $Q/KILL
      echo "JOB_KILL $b $(date)" >> $Q/worker.log
      kill -9 -- -$pid 2>/dev/null
    fi
    sleep 3
  done
  wait $pid
  rc=$?
  mv $Q/run/$b.log $Q/done/$b.log
  mv $Q/run/$j $Q/done/$j
  echo $rc > $Q/done/$b.rc
  echo "JOB_END $b rc=$rc $(date)" >> $Q/worker.log
done
echo "WORKER_STOP $NAME $(date)" | tee -a $Q/worker.log
