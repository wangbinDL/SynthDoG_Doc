#!/bin/bash
# CPU worker: re-render part k of N of a wave's affected chunks (rerender.py select) with the fixed engine, as
# wave_render.sh did for the first pass (same plan seeds, content dir and photo pool, parquet shards, JPEG shots), into
# <J>/scale2m_v2/_render/<W>; existing shards are skipped, so a killed part is simply rerun.
# usage: wave_rerender.sh <wave> <part k> <parts N> [browser processes, default 60]
set -u -o pipefail
W=${1:?wave}; K=${2:?part}; N=${3:?parts}; PROCS=${4:-60}
J=/mnt/wangbin02-jfs/processed/synthdog_doc
C=$J/content_2m/$W
V2=${V2ROOT:-$J/scale2m_v2}                 # V2ROOT: a canary root instead of the real one
OUT=$V2/_render/$W
LOG=/data/synthdog-doc/scale-2m-v2/logs/rerender/$W/render_$K.log
mkdir -p "$(dirname "$LOG")"
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted"; exit 3; }
case $W in w01|w02) A=$J/assets_2m ;; *) A=$J/assets_2m_full ;; esac      # the photo pool each wave was rendered with
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SDD_CONTENT_DIR=$C SDD_ASSET_DIR=${ASSET:-$A}
# photo existence from a list made once (missing_paths.py) instead of ~130k JuiceFS stat calls in every render process
[ -e $J/scale2m_v2/_missing_paths.txt ] && export SDD_MISSING_PATHS=$J/scale2m_v2/_missing_paths.txt
mkdir -p $OUT
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
{
  echo "START $(date) wave $W part $K/$N host $(hostname) procs $PROCS asset $SDD_ASSET_DIR missing-list ${SDD_MISSING_PATHS:-none} commit $(git rev-parse --short HEAD)"
  /home/wangbin02/anaconda3/bin/python3 -u -m synthdog_doc.generate --plan $V2/$W/_plan_rerender.jsonl \
      --plan-part "$K/$N" --version 7 --out $OUT --procs $PROCS --persistent --format parquet --shot jpeg --max-tasks 0 \
      >> $OUT/_stdout_$K.txt 2>&1
  rc=$?
  echo "GEN_EXIT=$rc $(tail -1 $OUT/_stdout_$K.txt)"
  [ $rc = 0 ] || exit $rc
  echo "WAVE_RERENDER_DONE $W $K/$N $(date)"
} 2>&1 | tee -a "$LOG"
