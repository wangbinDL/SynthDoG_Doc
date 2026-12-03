#!/bin/bash
# CPU worker: acceptance check of rendered waves, one wave or several together (ledger and reuse across the waves).
# usage: wave_verify.sh <waves, comma separated, e.g. w01,w02> <out json> [render root]
set -u
WS=${1:?waves}; OUTJ=${2:?out json}
OUTROOT=${3:-/mnt/wangbin02-jfs/processed/synthdog_doc/scale2m_rehearsal}
C=/mnt/wangbin02-jfs/processed/synthdog_doc/content_2m
ROOTS=""; PLANS=""; CONTENTS=""
for w in ${WS//,/ }; do
  ROOTS="${ROOTS:+$ROOTS,}$OUTROOT/$w"; PLANS="${PLANS:+$PLANS,}$C/$w/_plan.jsonl"; CONTENTS="${CONTENTS:+$CONTENTS,}$C/$w"
done
LOG=/data/synthdog-doc/scale-2m/logs/rehearsal/verify_${WS//,/_}.log
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
{
  echo "START $(date) waves $WS"
  /home/wangbin02/anaconda3/bin/python3 -u scripts/noreuse/verify_noreuse.py --root $ROOTS --plan $PLANS \
      --content $CONTENTS --out $OUTJ --procs 30
  echo "VERIFY_EXIT=$?"
  for w in ${WS//,/ }; do echo "$w $(du -sh $OUTROOT/$w | cut -f1) shards $(ls $OUTROOT/$w/shards | wc -l)"; done
  echo "WAVE_VERIFY_DONE $WS $(date)"
} 2>&1 | tee -a "$LOG"
