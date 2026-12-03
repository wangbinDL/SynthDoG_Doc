#!/bin/bash
# CPU worker: render one part of a wave's plan (generate.py --plan, parquet shards on JFS); existing shards are skipped,
# so a killed part is simply rerun.
# usage: wave_render.sh <wave> <part k, 0-based> <parts N> [browser processes, default 60] [out root]
# env: RUN (log dir name, default rehearsal), ASSET (photo pool dir)
# (generate.py --plan-part k/N renders chunks k, k+N, ...: parts are 0..N-1; the rehearsal's 1/2 + 2/2 left chunk 0
# unrendered)
# (nproc follows the OMP_NUM_THREADS the platform sets to 1, so the process count is a parameter, as in pilot_render.sh)
set -u -o pipefail
W=${1:?wave}; K=${2:?part}; N=${3:?parts}; PROCS=${4:-60}
OUTROOT=${5:-/mnt/wangbin02-jfs/processed/synthdog_doc/scale2m_rehearsal}
[ "$K" -ge 0 ] && [ "$K" -lt "$N" ] || { echo "FATAL part $K not in 0..$((N - 1))"; exit 2; }
C=/mnt/wangbin02-jfs/processed/synthdog_doc/content_2m/$W
OUT=$OUTROOT/$W
LOG=/data/synthdog-doc/scale-2m/logs/${RUN:-rehearsal}/$W/render_$K.log
mkdir -p "$(dirname "$LOG")"
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted"; exit 3; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SDD_CONTENT_DIR=$C SDD_ASSET_DIR=${ASSET:-/mnt/wangbin02-jfs/processed/synthdog_doc/assets_2m}
M=/mnt/wangbin02-jfs/processed/synthdog_doc/scale2m_v2/_missing_paths.txt   # (v2: photo existence from a list made once)
[ -n "${USE_MISSING_LIST:-}" ] && [ -e $M ] && export SDD_MISSING_PATHS=$M
mkdir -p $OUT
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
{
  echo "START $(date) wave $W part $K/$N host $(hostname) procs $PROCS"
  /home/wangbin02/anaconda3/bin/python3 -u -m synthdog_doc.generate --plan $C/_plan.jsonl --plan-part "$K/$N" \
      --version 7 --out $OUT --procs $PROCS --persistent --format parquet --shot jpeg --max-tasks 0 \
      >> $OUT/_stdout_$K.txt 2>&1
  rc=$?
  echo "GEN_EXIT=$rc $(tail -1 $OUT/_stdout_$K.txt)"
  echo "shards $(ls $OUT/shards | wc -l)"
  [ $rc = 0 ] || exit $rc
  echo "WAVE_RENDER_DONE $W $K/$N $(date)"
} 2>&1 | tee -a "$LOG"
