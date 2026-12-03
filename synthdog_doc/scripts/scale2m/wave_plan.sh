#!/bin/bash
# CPU worker: close one wave of the 2M library before rendering -- prose paragraph dedup, eval-set exclusion and the
# cross-wave / in-wave near-duplicate exclusion (finalize_library.py --waves [--prior]), then the no-reuse plan.
# usage: wave_plan.sh <wave> [earlier waves, comma separated, e.g. w01; absolute paths for other roots] [pages per
#        language x type, default 111]
# env: LANGS (default all 20), TYPES (document types to plan, default all), PAGES_BY_LANG (JSON {lang: pages}),
#      SLACK_PROSE (book units slack), RUN (log dir name), ASSET (photo pool: the plan counts usable photos as the renderer will), PRINTED (printed
#      ledger, finalize --prior-printed), REPAIR=1 (repair repeated exam questions), SKIP_PROSE=1, FORCE=1 (redo a
#      finalised wave; without it a wave with _exclude.json + _plan.jsonl is left as it is)
set -u -o pipefail
W=${1:?wave}; PRIOR_W=${2:-}; PAGES=${3:-111}
ROOT=/mnt/wangbin02-jfs/processed/synthdog_doc/content_2m
C=$ROOT/$W
PY=/home/wangbin02/anaconda3/bin/python3
LANGS=${LANGS:-en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it}
LOG=/data/synthdog-doc/scale-2m/logs/${RUN:-rehearsal}/$W/plan.log
export SDD_ASSET_DIR=${ASSET:-/mnt/wangbin02-jfs/processed/synthdog_doc/assets_2m}
mkdir -p "$(dirname "$LOG")"
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted"; exit 3; }
PRIOR=""
for p in ${PRIOR_W//,/ }; do case $p in /*) d=$p ;; *) d=$ROOT/$p ;; esac; PRIOR="${PRIOR:+$PRIOR,}$d"; done
if [ -s $C/_exclude.json ] && [ -s $C/_plan.jsonl ] && [ -z "${FORCE:-}" ]; then
  echo "WAVE_PLAN_ALREADY_DONE $W (FORCE=1 redoes it)"; exit 0
fi
EXTRA=(${PRINTED:+--prior-printed $PRINTED} ${REPAIR:+--repair-exams} ${SKIP_PROSE:+--skip-prose}
       --sig-cache ${SIG_CACHE:-$ROOT/_sigcache})              # earlier waves' MinHash signatures, computed once
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
{
  echo "START $(date) wave $W prior ${PRIOR:-none} pages $PAGES"
  echo "finalize args: ${PRIOR:+--prior $PRIOR} ${EXTRA[*]} assets $SDD_ASSET_DIR"
  $PY -u scripts/content/finalize_library.py --content $C --waves ${PRIOR:+--prior $PRIOR} "${EXTRA[@]}" \
      --out $C/_exclude.json.tmp --procs 20 --langs $LANGS || { echo "FINALIZE_FAILED"; exit 6; }
  mv $C/_exclude.json.tmp $C/_exclude.json; mv $C/_exclude.json.stats.json $C/_exclude.stats.json
  SEED=$(echo -n "$W" | cksum | cut -d' ' -f1)          # per wave: render seeds must not repeat across waves
  $PY -u scripts/content/plan_stream.py --content $C --langs $LANGS --pages $PAGES --chunk-pages 37 --seed $SEED \
      --exclude-ledger $C/_exclude.json --out $C/_plan.jsonl.tmp ${TYPES:+--types $TYPES} \
      ${PAGES_BY_LANG:+--pages-by-lang "$PAGES_BY_LANG"} ${SLACK_PROSE:+--slack-prose $SLACK_PROSE} \
      || { echo "PLAN_FAILED"; exit 7; }
  mv $C/_plan.jsonl.summary.json $C/_plan.summary.json; mv $C/_plan.jsonl.tmp $C/_plan.jsonl
  echo "chunks $(wc -l < $C/_plan.jsonl)"
  echo "WAVE_PLAN_DONE $W $(date)"
} 2>&1 | tee -a "$LOG"
