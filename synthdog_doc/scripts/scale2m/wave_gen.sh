#!/bin/bash
# CPU worker: all LLM content of one wave of the 2M library, as production would run it (several processes on the
# mid key's route pools; each Sol route takes 192 requests in flight in total, DeepSeek 256).
#   phase 1: packs (4 processes: 24 / Sol route, 64 on DeepSeek each) + news editing (4 processes: 12 / Sol route)
#   phase 2: paper / report enrichment (2 x 24 / route) + photos (news, feature, lesson, ppt: 4 x 36 / route)
# usage: wave_gen.sh <wave> <first job index> [phase 1|2|all] [per-kind counts, e.g. paper=83,exam=72,...]
# A wave prepared by wave_roll.py (<wave>/_ranges.json) generates its job index ranges and edits its whole cut news pool
# (first index / counts are then ignored). env: RUN (log dir name, default rehearsal), ASSET (photo pool dir), LANGS
# (default all 20; a lane of the full run passes its own), NPROC (pack / news-photo processes, default 5: languages dealt
# by their work, longest first), NEWS_NPROC (news editing processes, default 2: languages balanced by their cut news pool, the
# largest first), SOL_CAP / DS_CAP / NEWS_CAP (in flight per route and process, default 24 / 64 / 48: alone a lane's
# phase 1 holds 4 x 24 + 2 x 48 = 192 per Sol route, the routes' cap; lanes sharing them scale down, llm._share_watch).
# Every step resumes (finished items are skipped), so the script can be rerun after a kill.
set -u
W=${1:?wave}; F=${2:?first index}; PHASE=${3:-all}
N=${4:-paper=83,exam=72,ppt=22,report=59,lesson=67,feature=46}
ROOT=/mnt/wangbin02-jfs/processed/synthdog_doc/content_2m
C=$ROOT/$W
LOGD=/data/synthdog-doc/scale-2m/logs/${RUN:-rehearsal}/$W
PY=/home/wangbin02/anaconda3/bin/python3
LANGS=${LANGS:-en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it}   # photo_assign / pack_enrich
                                                                    # default to the 10 legacy languages: always passed
# languages over processes by their work, longest first (round-robin gave 10 languages 3 + 3 + 2 + 2: the 3-language
# processes ran ~50 % longer): packs by the jobs of _ranges.json, news photos by the wave's news stories
balance() {   # balance <weights json {lang: n}> <groups>
  $PY - "$1" "$2" <<'PYEOF'
import json, sys
w, n = json.loads(sys.argv[1]), int(sys.argv[2])
groups, load = [[] for _ in range(min(n, len(w)))], [0] * min(n, len(w))
for lg in sorted(w, key=lambda x: -w[x]):
    k = load.index(min(load))
    groups[k].append(lg)
    load[k] += w[lg] or 1
print("\n".join(",".join(g) for g in groups if g))
PYEOF
}
PW=$($PY -c "
import json, sys
from pathlib import Path
c, langs = Path(sys.argv[1]), sys.argv[2].split(',')
r = json.loads((c / '_ranges.json').read_text()) if (c / '_ranges.json').exists() else {}
print(json.dumps({lg: sum(b - a for a, b in (r.get(lg) or {}).values()) for lg in langs}))" "$C" "$LANGS")
NPROC=${NPROC:-5}                     # 10 languages -> 2 each, 20 -> 4 each; packs hold 96 / route in all
mapfile -t LGROUPS < <(balance "$PW" $NPROC)
# news: the languages' cut pools differ a lot (zh-Hans needs ~4x the raw articles of en): longest processing first
mapfile -t NGROUPS < <($PY - "$C" "$LANGS" "${NEWS_NPROC:-2}" <<'PYEOF'
import sys
from pathlib import Path
c, langs, n = Path(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3])
size = {lg: sum(1 for _ in open(c / "news_pool" / f"{lg}.jsonl", encoding="utf-8"))
        if (c / "news_pool" / f"{lg}.jsonl").exists() else 0 for lg in langs}
groups = [[] for _ in range(min(n, len(langs)))]
load = [0] * len(groups)
for lg in sorted(langs, key=lambda x: -size[x]):
    k = load.index(min(load))
    groups[k].append(lg)
    load[k] += size[lg]
print("\n".join(",".join(g) for g in groups if g))
PYEOF
)
export SDD_ASSET_DIR=${ASSET:-/mnt/wangbin02-jfs/processed/synthdog_doc/assets_2m}
mkdir -p "$LOGD"
for i in $(seq 1 120); do mountpoint -q /mnt/wangbin02-jfs && break; sleep 1; done
mountpoint -q /mnt/wangbin02-jfs || { echo "FATAL JFS not mounted"; exit 3; }
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
COUNTS=$($PY -c "import sys; print(','.join(f'{k}={int(v) + int(sys.argv[2])}' for k, v in (x.split('=') for x in sys.argv[1].split(','))))" "$N" "$F")
if [ -s $C/_ranges.json ]; then
  GEN_ARGS=(--ranges $C/_ranges.json); NEWS_N=1000000      # rolled wave: index ranges, the whole cut news pool
else
  GEN_ARGS=(--first $F --counts "$COUNTS"); NEWS_N=2600
fi
touch $C/_gen_started                                       # wave_roll.py refuses to roll into this wave from now on
echo "START $(date) wave $W gen ${GEN_ARGS[*]} news_n $NEWS_N phase $PHASE assets $SDD_ASSET_DIR host $(hostname) user $(id -un)"

# every process of a phase must exit 0, and the phase's own output must be there (gen_check.py: a rolled wave's files
# are pre-filled with carried rows, so a non-empty file proves nothing)
waitall() {
  local bad=0 p
  for p in "$@"; do wait $p || { echo "PROCESS_FAILED pid $p rc $?"; bad=1; }; done
  return $bad
}

# news photos start as soon as the news editing is done (packs may still be generating: they are independent), so the
# photo tail no longer waits for the slowest pack process; per route: packs 96 + news photos 96, later enrichment 48 +
# feature / lesson / ppt photos 48 + news photos 96 = 192
NPH=()
start_news_photos() {
  NW=$($PY -c "
import json, sys
from pathlib import Path
c, langs = Path(sys.argv[1]), sys.argv[2].split(',')
def todo(lg):   # stories photo_assign will work on: news, without a photo row yet (non-news rows are most of zh-Hans)
    f, p = c / lg / 'news.jsonl', c / lg / 'news_photos.jsonl'
    if not f.exists():
        return 0
    have = set()
    for x in open(p, encoding='utf-8') if p.exists() else []:
        try:
            have.add(json.loads(x)['_idx'])
        except ValueError:
            pass
    n = 0
    for x in open(f, encoding='utf-8'):
        try:
            d = json.loads(x)
        except ValueError:
            continue
        n += d.get('is_news', True) is not False and d.get('_idx') not in have
    return n
print(json.dumps({lg: todo(lg) for lg in langs}))" "$C" "$LANGS")
  mapfile -t PGROUPS < <(balance "$NW" $NPROC)
  for g in "${!PGROUPS[@]}"; do
    $PY -u -m synthdog_doc.photo_assign --kind news --strict --content $C --langs "${PGROUPS[$g]}" --cap $((96 / NPROC)) \
        --workers $((384 / NPROC)) \
        >> $LOGD/photos_news_$g.log 2>&1 &
    NPH+=($!)
  done
  echo "news photo groups ${PGROUPS[*]} | pids ${NPH[*]} $(date +%T)"
}
stop_news_photos() { [ ${#NPH[@]} -gt 0 ] && kill "${NPH[@]}" 2>/dev/null; wait "${NPH[@]}" 2>/dev/null; NPH=(); }

if [ "$PHASE" = 1 ] || [ "$PHASE" = all ]; then
  ppids=(); npids=()
  for g in "${!LGROUPS[@]}"; do
    $PY -u scripts/content/gen_packs.py --out $C --seeds $ROOT/library/seeds --langs "${LGROUPS[$g]}" "${GEN_ARGS[@]}" \
        --sol-cap ${SOL_CAP:-$((96 / NPROC))} --ds-cap ${DS_CAP:-$((256 / NPROC))} >> $LOGD/packs_$g.log 2>&1 &
    ppids+=($!)
  done
  for g in "${!NGROUPS[@]}"; do
    $PY -u scripts/content/news_edit.py --pool $C/news_pool --out $C --langs "${NGROUPS[$g]}" --n $NEWS_N --batch 8 \
        --cap ${NEWS_CAP:-48} >> $LOGD/news_$g.log 2>&1 &
    npids+=($!)
  done
  echo "pack groups ${LGROUPS[*]} | news groups ${NGROUPS[*]}"
  echo "phase 1 pids ${ppids[*]} ${npids[*]}"
  waitall "${npids[@]}"; nok=$?
  echo "NEWS_EDIT_ALL_DONE $(date)"
  if [ "$PHASE" = all ] && [ $nok = 0 ]; then start_news_photos; fi
  waitall "${ppids[@]}"; pok=$?
  echo "PHASE1_DONE $(date)"; grep -h "GEN_PACKS_DONE\|NEWS_EDIT_DONE" $LOGD/packs_*.log $LOGD/news_*.log
  $PY scripts/scale2m/gen_check.py --content $C --phase 1 --langs $LANGS || { stop_news_photos; exit 4; }
  [ $nok = 0 ] && [ $pok = 0 ] || { stop_news_photos; exit 4; }
fi

if [ "$PHASE" = 2 ] || [ "$PHASE" = all ]; then
  pids=()
  for k in paper report; do
    $PY -u -m synthdog_doc.pack_enrich --kind $k --content $C --langs $LANGS --cap 24 --workers 96 \
        >> $LOGD/enrich_$k.log 2>&1 &
    pids+=($!)
  done
  for k in feature lesson; do
    $PY -u -m synthdog_doc.photo_assign --kind $k --strict --content $C --langs $LANGS --cap 16 --workers 64 \
        >> $LOGD/photos_$k.log 2>&1 &
    pids+=($!)
  done
  [ ${#NPH[@]} -gt 0 ] || start_news_photos       # phase 2 alone (or the news editing failed before)
  $PY -u -m synthdog_doc.photo_assign --kind ppt --content $C --langs $LANGS --cap 16 --workers 64 \
      >> $LOGD/photos_ppt.log 2>&1 &
  pids+=($!)
  echo "phase 2 pids ${pids[*]} + news photos ${NPH[*]}"
  waitall "${pids[@]}" "${NPH[@]}"; ok=$?
  echo "PHASE2_DONE $(date)"; tail -qn 1 $LOGD/enrich_*.log $LOGD/photos_*.log
  $PY scripts/scale2m/gen_check.py --content $C --phase 2 --langs $LANGS || exit 5
  [ $ok = 0 ] || exit 5
fi
[ "$PHASE" = 1 ] || touch $C/_gen_done
echo "WAVE_GEN_DONE $W $(date)"
