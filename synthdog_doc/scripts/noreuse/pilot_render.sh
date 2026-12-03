#!/bin/bash
# CPU worker: render one part of the no-reuse pilot plan (generate.py --plan, parquet shards on JFS).
# usage: pilot_render.sh <plan suffix a|b> <part k> <parts N>   (a: 7 types, b: newspaper + magazine, which need the
# news photos); shards that already exist are skipped, so a part can be rerun
set -u
S=${1:?plan a|b}; K=${2:?part}; N=${3:?parts}
LOG=/data/synthdog-doc/packs-1129/logs/pilot_render_${S}${K}.log
exec > >(tee -a "$LOG") 2>&1
echo "START $(date) part $K/$N"; hostname; id -un; nproc; free -g | head -2
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted"; exit 3; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDD_CONTENT_DIR=/data/synthdog-doc/content_v2
OUT=/mnt/wangbin02-jfs/processed/synthdog_doc/noreuse_pilot/v2   # v1: first render, superseded (Latin lines in CJK/Thai dropped, page names not unique)
mkdir -p $OUT
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
/home/wangbin02/anaconda3/bin/python3 -u -m synthdog_doc.generate --plan /data/synthdog-doc/packs-1129/plan/plan_v1_${S}.jsonl \
  --plan-part "$K/$N" --version 7 --out $OUT --procs 60 --persistent --format parquet --shot jpeg --max-tasks 0 \
  > $OUT/_stdout_${S}${K}.txt 2>&1
rc=$?
echo "GEN_EXIT=$rc $(tail -1 $OUT/_stdout_${S}${K}.txt)"
ls $OUT/shards | wc -l
date
echo PILOT_RENDER_DONE
