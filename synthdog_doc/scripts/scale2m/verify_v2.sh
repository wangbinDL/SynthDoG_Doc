#!/bin/bash
# Acceptance of one lane of the 2M v2 dataset on a CPU worker: verify_noreuse over every v2 root of the lane (rehearsal
# and canary waves w01-w05, the lane's waves 06-25 re-assembled under scale2m_v2, the books-only wave 26), then the
# gate of the books-only wave (book cells: --lang-block 0.9).
# usage: verify_v2.sh A|B
set -u -o pipefail
L=${1:?A|B}; p=$(echo $L | tr AB ab); lane=full$L
J=/mnt/wangbin02-jfs/processed/synthdog_doc
C=$J/content_2m
RES=/data/synthdog-doc/scale-2m-v2/$lane
PY=/home/wangbin02/anaconda3/bin/python3
mkdir -p $RES
WAVES="w01 w02 w03 w04 w05 $(printf "${p}%02d " $(seq 6 26))"
ROOTS=""; PLANS=""; CONTENTS=""
for w in $WAVES; do
  ROOTS="${ROOTS:+$ROOTS,}$J/scale2m_v2/$w"; PLANS="${PLANS:+$PLANS,}$C/$w/_plan.jsonl"; CONTENTS="${CONTENTS:+$CONTENTS,}$C/$w"
done
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
{
  echo "START $(date) lane $L waves $WAVES"
  $PY -u scripts/noreuse/verify_noreuse.py --root $ROOTS --plan $PLANS --content $CONTENTS --out $RES/verify_${p}26.json.tmp \
      --printed-out $RES/printed_${p}26.json --procs 60 || { echo "VERIFY_FAILED"; exit 2; }
  mv $RES/verify_${p}26.json.tmp $RES/verify_${p}26.json
  $PY scripts/scale2m/wave_gate.py --verify $RES/verify_${p}26.json --wave "25:" --plan $C/${p}26/_plan.jsonl \
      --stats $C/${p}26/_exclude.stats.json --lang-block 0.9 | tee $RES/gate_${p}26.json
  echo "VERIFY_V2_DONE $L rc=${PIPESTATUS[0]} $(date)"
} 2>&1 | tee -a /data/synthdog-doc/scale-2m-v2/logs/verify_$L.log
