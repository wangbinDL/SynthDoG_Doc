#!/bin/bash
# CPU worker: all LLM content of one wave of the 2M library, as production would run it (several processes on the
# mid key's route pools; each Sol route takes 192 requests in flight in total, DeepSeek 256).
#   phase 1: packs (4 processes: 24 / Sol route, 64 on DeepSeek each) + news editing (4 processes: 12 / Sol route)
#   phase 2: paper / report enrichment (2 x 24 / route) + photos (news, feature, lesson, ppt: 4 x 36 / route)
# usage: wave_gen.sh <wave> <first job index> [phase 1|2|all] [per-kind counts, e.g. paper=83,exam=72,...]
# Every step resumes (finished items are skipped), so the script can be rerun after a kill.
set -u
W=${1:?wave}; F=${2:?first index}; PHASE=${3:-all}
N=${4:-paper=83,exam=72,ppt=22,report=59,lesson=67,feature=46}
ROOT=/mnt/wangbin02-jfs/processed/synthdog_doc/content_2m
C=$ROOT/$W
LOGD=/data/synthdog-doc/scale-2m/logs/rehearsal/$W
PY=/home/wangbin02/anaconda3/bin/python3
LGROUPS=("en,zh-Hans,hi,es,ar" "fr,bn,pt,id,ur" "ru,de,ja,vi,ko" "zh-Hant,tr,fa,th,it")
LANGS=en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it   # photo_assign / pack_enrich default to
                                                                              # the 10 legacy languages
export SDD_ASSET_DIR=/mnt/wangbin02-jfs/processed/synthdog_doc/assets_2m
mkdir -p "$LOGD"
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted"; exit 3; }
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
COUNTS=$($PY -c "import sys; print(','.join(f'{k}={int(v) + int(sys.argv[2])}' for k, v in (x.split('=') for x in sys.argv[1].split(','))))" "$N" "$F")
echo "START $(date) wave $W first $F counts $COUNTS phase $PHASE host $(hostname) user $(id -un)"

# gate: every language must have non-empty output for every kind of the phase (a silent default once skipped half)
cover() {
  $PY - "$C" "$LANGS" "$@" <<'PYEOF'
import sys
from pathlib import Path
c, langs, kinds = Path(sys.argv[1]), sys.argv[2].split(","), sys.argv[3:]
miss = [f"{lg}/{k}" for lg in langs for k in kinds if not (c / lg / f"{k}.jsonl").exists() or (c / lg / f"{k}.jsonl").stat().st_size == 0]
print("COVERAGE_OK" if not miss else f"COVERAGE_FAIL {len(miss)} missing: {miss[:12]}")
sys.exit(1 if miss else 0)
PYEOF
}

if [ "$PHASE" = 1 ] || [ "$PHASE" = all ]; then
  pids=()
  for g in 0 1 2 3; do
    $PY -u scripts/content/gen_packs.py --out $C --seeds $ROOT/library/seeds --langs "${LGROUPS[$g]}" --first $F \
        --counts "$COUNTS" --sol-cap 24 --ds-cap 64 >> $LOGD/packs_$g.log 2>&1 &
    pids+=($!)
    $PY -u scripts/content/news_edit.py --pool $C/news_pool --out $C --langs "${LGROUPS[$g]}" --n 2600 --batch 8 \
        --cap 12 >> $LOGD/news_$g.log 2>&1 &
    pids+=($!)
  done
  echo "phase 1 pids ${pids[*]}"
  wait "${pids[@]}"
  echo "PHASE1_DONE $(date)"; grep -h "GEN_PACKS_DONE\|NEWS_EDIT_DONE" $LOGD/packs_*.log $LOGD/news_*.log
  cover paper exam ppt report lesson feature news || exit 4
fi

if [ "$PHASE" = 2 ] || [ "$PHASE" = all ]; then
  pids=()
  for k in paper report; do
    $PY -u -m synthdog_doc.pack_enrich --kind $k --content $C --langs $LANGS --cap 24 --workers 96 \
        >> $LOGD/enrich_$k.log 2>&1 &
    pids+=($!)
  done
  for k in news feature lesson; do
    $PY -u -m synthdog_doc.photo_assign --kind $k --strict --content $C --langs $LANGS --cap 36 --workers 144 \
        >> $LOGD/photos_$k.log 2>&1 &
    pids+=($!)
  done
  $PY -u -m synthdog_doc.photo_assign --kind ppt --content $C --langs $LANGS --cap 36 --workers 144 \
      >> $LOGD/photos_ppt.log 2>&1 &
  pids+=($!)
  echo "phase 2 pids ${pids[*]}"
  wait "${pids[@]}"
  echo "PHASE2_DONE $(date)"; tail -qn 1 $LOGD/enrich_*.log $LOGD/photos_*.log
  cover paper_x report_x news_photos feature_photos lesson_photos ppt_photos || exit 5
fi
echo "WAVE_GEN_DONE $W $(date)"
