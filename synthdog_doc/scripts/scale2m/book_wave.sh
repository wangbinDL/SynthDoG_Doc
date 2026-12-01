#!/bin/bash
# Books-only wave of the 2M v2 run (step 5) on a CPU worker: content dir from the replacement library (book_wave_prep.py),
# finalise (paragraph dedup, eval-set exclusion, near-duplicates against every earlier wave of the lane) + book-only plan
# (wave_plan.sh with TYPES=book and per-language pages), then render all parts into <out root>/<W>.
# usage: book_wave.sh <W: a26|b26|a26c|b26c> <out root> [prep args, e.g. --langs ar,zh-Hans --pages 74]
set -u -o pipefail
W=${1:?wave}; OUTROOT=${2:?out root}; shift 2
J=/mnt/wangbin02-jfs/processed/synthdog_doc
S=/data/code/ocr/synthdog-noreuse/synthdog_doc/scripts/scale2m
PY=/home/wangbin02/anaconda3/bin/python3
RES=/data/synthdog-doc/scale-2m
LOG=/data/synthdog-doc/scale-2m-v2/logs/book_$W.log
case $W in
  a*) PRIOR=/data/synthdog-doc/content_v2,w01,w02,w03,w04,w05,$(printf 'a%02d,' $(seq 6 25)); PRINTED=$RES/fullA/printed_all_a25.json ;;
  b*) PRIOR=/data/synthdog-doc/content_v2,w01,w02,w03,w04,w05,$(printf 'b%02d,' $(seq 6 25)); PRINTED=$RES/fullB/printed_all_b25.json ;;
esac
PRIOR=${PRIOR%,}${PRIOR_EXTRA:+,$PRIOR_EXTRA}     # PRIOR_EXTRA: e.g. b26 for the top-up wave b27
PRINTED=${PRINTED_OVERRIDE:-$PRINTED}               # PRINTED_OVERRIDE: a ledger that covers the extra prior waves
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted"; exit 3; }
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
{
  echo "START $(date) wave $W out $OUTROOT commit $(git rev-parse --short HEAD)"
  if [ ! -s $J/content_2m/$W/_plan.jsonl ]; then
    $PY -u $S/book_wave_prep.py --drops /data/synthdog-doc/scale-2m-v2/results/drops_v1/book_drop_stats.json --waves $W "$@" \
        || { echo "PREP_FAILED"; exit 4; }
  fi
  C=$J/content_2m/$W
  LANGS=$(cat $C/_langs.txt) TYPES=book PAGES_BY_LANG="$(cat $C/_pages_by_lang.json)" SLACK_PROSE=${SLACK_PROSE:-2.5} \
      RUN=v2 ASSET=$J/assets_2m_full PRINTED=$PRINTED bash $S/wave_plan.sh $W $PRIOR 111 || { echo "PLAN_FAILED"; exit 5; }
  [ -n "${PLAN_ONLY:-}" ] && { echo "BOOK_WAVE_PLANNED $W $(date)"; exit 0; }   # PLAN_ONLY=1: render parts elsewhere
  USE_MISSING_LIST=1 RUN=v2 ASSET=$J/assets_2m_full bash $S/wave_render.sh $W 0 1 ${PROCS:-60} $OUTROOT || { echo "RENDER_FAILED"; exit 6; }
  echo "BOOK_WAVE_DONE $W $(date)"
} 2>&1 | tee -a $LOG
