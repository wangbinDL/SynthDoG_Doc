#!/bin/bash
# CPU worker: close one wave of the 2M library before rendering -- prose paragraph dedup, eval-set exclusion and the
# cross-wave / in-wave near-duplicate exclusion (finalize_library.py --waves [--prior]), then the no-reuse plan.
# usage: wave_plan.sh <wave> [earlier waves, comma separated, e.g. w01] [pages per language x type, default 111]
set -u
W=${1:?wave}; PRIOR_W=${2:-}; PAGES=${3:-111}
ROOT=/mnt/wangbin02-jfs/processed/synthdog_doc/content_2m
C=$ROOT/$W
PY=/home/wangbin02/anaconda3/bin/python3
LANGS=en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it
LOG=/data/synthdog-doc/scale-2m/logs/rehearsal/$W/plan.log
mkdir -p "$(dirname "$LOG")"
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted"; exit 3; }
PRIOR=""
for p in ${PRIOR_W//,/ }; do PRIOR="${PRIOR:+$PRIOR,}$ROOT/$p"; done
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
{
  echo "START $(date) wave $W prior ${PRIOR:-none} pages $PAGES"
  $PY -u scripts/content/finalize_library.py --content $C --waves ${PRIOR:+--prior $PRIOR} --out $C/_exclude.json \
      --procs 20 --langs $LANGS
  $PY -u scripts/content/plan_stream.py --content $C --langs $LANGS --pages $PAGES --chunk-pages 37 \
      --exclude-ledger $C/_exclude.json --out $C/_plan.jsonl
  echo "chunks $(wc -l < $C/_plan.jsonl)"
  echo "WAVE_PLAN_DONE $W $(date)"
} 2>&1 | tee -a "$LOG"
