#!/bin/bash
# Driver of serial waves of the 2M run on long-lived workers (worker_loop.sh queues). For each wave:
#   roll (wave_roll.py) -> generate (wave_gen.sh) -> finalise + plan (wave_plan.sh) -> render (one part per worker)
#   -> verify (verify_noreuse.py over every rendered wave: the ledger is checked across waves) -> gate (wave_gate.py)
# It stops at a failed step (after one retry: every step resumes) or a blocked gate. A rerun skips what is done
# (wave_roll / wave_plan keep their outputs, wave_gen marks _gen_done, rendering skips existing shards).
# The workspace does not see JFS: every check of wave files runs inside a job; jobs copy small outputs to $RES.
# usage (tmux on the workspace): run_waves.sh <run> <previous wave> <wave> [wave ...]
# env: WORKERS    queue names (default "w0 w1 w2 w3"); the first one also rolls, generates, plans and verifies
#      INJECT=1   canary failure injection: 2nd wave -- KILL one render part mid-way, rerun it; 3rd wave -- move two
#                 shards away after rendering: the gate must block; re-render: the gate must pass
#      PAUSE=1    wait for $RES/GO_<wave> after each roll (inspect $RES/roll_<wave>/ first)
#      PAGES      pages per language x document type of a wave (default 111: ~20k pages per wave)
#      ROOTS_BEFORE, PRIOR_BASE, PRINTED_BASE, PRINTED_PREV: the waves rendered before this run (default: rehearsal)
#      LANGS      the run's languages (default all 20). Languages share nothing (dedup, ledger and eval checks are per
#                 language), so the full run is split into lanes: one driver per language group, RUN names apart
#      RENDER_WORKERS  queues that render (default: WORKERS); the first of WORKERS rolls, generates, plans, verifies
#      SHARE=1    lanes share the model routes: a lane marks itself in $Q/SOLSHARE while it generates, and every
#                 generating process runs at cap / (lanes generating) (llm._share_watch): alone a lane takes the full
#                 capacity, two lanes split it, nobody waits for a lock
#      PAGES_FIRST pages per language x type of the run's first wave (default PAGES): ramp up
#      NEWS_POOLS news pools under content_2m, in order (default news_pool)
set -u
RUN=${1:?run}; P=${2:?previous wave}; shift 2; WAVES=("$@")
CODE=/data/code/ocr/synthdog-noreuse/synthdog_doc
S=$CODE/scripts/scale2m
J=/mnt/wangbin02-jfs/processed/synthdog_doc
C=$J/content_2m
OUT=$J/scale2m_$RUN
Q=/data/synthdog-doc/scale-2m/queue
RES=/data/synthdog-doc/scale-2m/$RUN
PY=/home/wangbin02/anaconda3/bin/python3
read -ra WK <<< "${WORKERS:-w0 w1 w2 w3}"
G=${WK[0]}
read -ra RW <<< "${RENDER_WORKERS:-${WK[*]}}"
N=${#RW[@]}
LANGS=${LANGS:-en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it}
SHARE_DIR=$Q/SOLSHARE
MARK=""
ROOTS=${ROOTS_BEFORE:-$J/scale2m_rehearsal/w01,$J/scale2m_rehearsal/w02}
PRIOR=${PRIOR_BASE:-/data/synthdog-doc/content_v2,w01,w02}
PRINTED_ALL=${PRINTED_BASE:-/data/synthdog-doc/scale-2m/results/printed_all.json}
PRINTED_PREV=${PRINTED_PREV:-/data/synthdog-doc/scale-2m/results/printed_w01_w02.json}
mkdir -p $RES
log() { echo "[$(date '+%F %T')] $*" | tee -a $RES/driver.log; }
die() { log "RUN_STOPPED $*"; exit 1; }

submit() {   # submit <worker> <job>; job body on stdin
  local w=$1 j=$2
  mkdir -p $Q/$w/todo $Q/$w/done
  rm -f $Q/$w/done/$j.rc $Q/$w/done/$j.log $Q/$w/done/$j.sh
  { echo "#!/bin/bash"; echo "set -e -u -o pipefail"
    echo "export RUN=$RUN LANGS=$LANGS ASSET=$J/assets_2m_full SDD_ASSET_DIR=$J/assets_2m_full"
    [ -n "${SHARE:-}" ] && echo "export SOL_SHARE_DIR=$SHARE_DIR SOL_SHARE_ME=$RUN"
    echo "cd $CODE"; cat; } \
    > $Q/$w/todo/.$j.tmp && mv $Q/$w/todo/.$j.tmp $Q/$w/todo/$j.sh
  log "SUBMIT $w $j"
}
waitjob() {  # waitjob <worker> <job>: its rc (99: the worker's heartbeat is older than 5 minutes)
  local w=$1 j=$2 hb rc
  local stale=0
  while [ ! -e $Q/$w/done/$j.rc ]; do
    [ -n "$MARK" ] && touch $MARK 2>/dev/null             # this lane is generating: keep its share marker fresh
    hb=$(cat $Q/$w/HEARTBEAT 2>/dev/null || true)
    if [ -n "$hb" ] && [ $(( $(date +%s) - hb )) -gt 300 ]; then
      stale=$((stale + 1))                  # two stale reads in a row (an unreadable file is not counted)
      [ $stale -ge 2 ] && { log "WORKER_LOST $w during $j"; return 99; }
    else
      stale=0
    fi
    sleep 15
  done
  sleep 1
  rc=$(cat $Q/$w/done/$j.rc)
  log "DONE $w $j rc=$rc"
  return "${rc:-98}"
}
run1() {     # run1 <worker> <job>: submit (body on stdin), wait, one retry
  local w=$1 j=$2 body rc=0
  body=$(cat)
  for t in 1 2; do
    printf '%s\n' "$body" | submit $w $j
    waitjob $w $j && return 0
    rc=$?
    [ $rc = 99 ] && return 99
    log "FAILED $w $j rc=$rc try $t:"; tail -n 15 $Q/$w/done/$j.log 2>/dev/null | sed 's/^/    /' | tee -a $RES/driver.log
  done
  return $rc
}
share_on() {      # this lane generates: its marker makes every generating process size its caps by the lanes active
  [ -n "${SHARE:-}" ] || return 0
  mkdir -p $SHARE_DIR; MARK=$SHARE_DIR/$RUN; touch $MARK
  log "SHARE on ($(ls $SHARE_DIR | tr '\n' ' '))"
}
share_off() {
  [ -n "$MARK" ] || return 0
  rm -f $MARK; MARK=""; log "SHARE off"
}
# no EXIT trap: a driver stopped by hand (to restart it) must not drop the marker while its generation job still runs
# on the worker; a marker left by a driver that died expires after 90 minutes (llm._share_watch)

render_all() {   # render_all <wave> [inject kill]: one part per render worker, a failed part rerun once
  local W=$1 k rc
  for k in $(seq 0 $((N - 1))); do
    echo "bash $S/wave_render.sh $W $k $N ${PROCS:-60} $OUT" | submit ${RW[$k]} render_${W}_$k
  done
  if [ "${2:-}" = kill ] && [ $N -gt 1 ]; then
    sleep ${KILL_AFTER:-150}
    echo render_${W}_1 > $Q/${RW[1]}/KILL          # the worker kills that job only
    log "INJECT KILL render part 1 of $W on ${RW[1]}"
    waitjob ${RW[1]} render_${W}_1
    rc=$?
    [ $rc = 137 ] && log "INJECT killed part 1 (rc 137): rerunning it" || log "INJECT_MISSED part 1 ended rc $rc"
    [ $rc = 99 ] && return 99
    if [ $rc != 0 ]; then
      echo "bash $S/wave_render.sh $W 1 $N ${PROCS:-60} $OUT" | submit ${RW[1]} render_${W}_1
    fi
  fi
  for k in $(seq 0 $((N - 1))); do
    waitjob ${RW[$k]} render_${W}_$k && continue
    rc=$?
    [ $rc = 99 ] && return 99
    log "RERUN render part $k of $W (rc $rc)"
    echo "bash $S/wave_render.sh $W $k $N ${PROCS:-60} $OUT" | submit ${RW[$k]} render_${W}_$k
    waitjob ${RW[$k]} render_${W}_$k || return $?
  done
}
verify_gate() {  # verify_gate <wave> <tag index> <job suffix>: 0 pass, 1 blocked, other = failure
  local W=$1 T=$2 j=vg_$1_$3 plans="" contents="" r
  for r in ${ROOTS//,/ }; do
    plans="${plans:+$plans,}$C/$(basename $r)/_plan.jsonl"; contents="${contents:+$contents,}$C/$(basename $r)"
  done
  submit $G $j <<EOF
$PY -u scripts/noreuse/verify_noreuse.py --root $ROOTS --plan $plans --content $contents --out $RES/verify_$W.json.tmp \\
    --printed-out $RES/printed_$W.json --procs 60 || exit 2
mv $RES/verify_$W.json.tmp $RES/verify_$W.json
$PY scripts/scale2m/wave_gate.py --verify $RES/verify_$W.json --wave "$T:" --plan $C/$W/_plan.jsonl \\
    --stats $C/$W/_exclude.stats.json | tee $RES/gate_$W.json
EOF
  waitjob $G $j                              # 0 pass, 1 blocked, 2 verify failed, 3 gate failed, 97/99 worker
}

log "RUN_START $RUN prev $P waves ${WAVES[*]} workers ${WK[*]} render ${RW[*]} langs $LANGS pages ${PAGES:-111} inject ${INJECT:-0}"
ALLW=$(printf '%s\n' "${WK[@]}" "${RW[@]}" | sort -u | tr '\n' ' ')
NW=$(echo $ALLW | wc -w)
for t in $(seq 1 90); do                     # every worker must be up (fresh heartbeat) before the first job
  up=0
  for w in $ALLW; do
    hb=$(cat $Q/$w/HEARTBEAT 2>/dev/null || echo 0)
    [ $(( $(date +%s) - ${hb:-0} )) -lt 120 ] && up=$((up + 1))
  done
  [ $up = $NW ] && break
  [ $t = 1 ] && log "waiting for workers $ALLW ($up up)"
  [ $t = 90 ] && die "workers not up after 30 minutes ($up of $NW)"
  sleep 20
done
log "WORKERS_UP $ALLW"
NB=$(echo $ROOTS | tr ',' '\n' | wc -l)
for i in "${!WAVES[@]}"; do
  W=${WAVES[$i]}
  PG=${PAGES:-111}; [ $i = 0 ] && PG=${PAGES_FIRST:-$PG}
  log "WAVE_START $W (prev $P, $PG pages per language x type)"
  run1 $G roll_$W <<EOF || die "roll $W"
$PY -u scripts/scale2m/wave_roll.py --root $C --prev $P --next $W --printed $PRINTED_PREV --printed-key $P \\
    --state $RES/roll_state.json --news-pools ${NEWS_POOLS:-news_pool} --plan-pages $PG --langs $LANGS
mkdir -p $RES/roll_$W && cp $C/$W/_roll.json $C/$W/_wave.json $C/$W/_ranges.json $RES/roll_$W/
EOF
  if [ -n "${PAUSE:-}" ]; then
    log "PAUSED before generating $W: touch $RES/GO_$W to continue"
    until [ -e $RES/GO_$W ]; do sleep 20; done
  fi
  share_on
  run1 $G gen_$W <<EOF || die "generate $W"
if [ -e $C/$W/_gen_done ]; then echo GEN_ALREADY_DONE; exit 0; fi
bash $S/wave_gen.sh $W 0 all
EOF
  share_off
  run1 $G plan_$W <<EOF || die "plan $W"
export PRINTED=$PRINTED_ALL REPAIR=1 SKIP_PROSE=1
bash $S/wave_plan.sh $W $PRIOR $PG
mkdir -p $RES/plan_$W && cp $C/$W/_exclude.stats.json $C/$W/_plan.summary.json $RES/plan_$W/
EOF
  render_all $W $([ -n "${INJECT:-}" ] && [ $i = 1 ] && echo kill) || die "render $W"
  ROOTS="$ROOTS,$OUT/$W"
  T=$((NB + i))
  if [ -n "${INJECT:-}" ] && [ $i = 2 ]; then
    run1 $G inject_$W <<EOF || die "inject $W"
mkdir -p $OUT/$W/_quarantine
files=\$(ls $OUT/$W/shards | grep '\.parquet$' | sort | head -n 2 || true)
for f in \$files; do mv $OUT/$W/shards/\$f $OUT/$W/_quarantine/; echo "MOVED \$f"; done
[ -n "\$files" ]
EOF
    log "INJECT moved two shards of $W away: the gate must block"
    verify_gate $W $T lost; rc=$?
    [ $rc = 1 ] && grep -q empty_chunks $RES/gate_$W.json || die "gate of $W did not block on the two missing shards (rc $rc)"
    log "INJECT gate blocked as expected: $(cat $RES/gate_$W.json | head -c 400)"
    sleep 150                 # the moved shards' entries stay visible to the other workers' JuiceFS clients for a while
    render_all $W || die "re-render $W"   # (a rename keeps the inode): re-rendering at once skipped them (canary w05)
  fi
  verify_gate $W $T final; rc=$?
  [ $rc = 0 ] || die "gate $W rc $rc: $(head -c 600 $RES/gate_$W.json 2>/dev/null)"
  $PY - $PRINTED_ALL $RES/printed_$W.json $RES/printed_all_$W.json <<'PYEOF' || die "printed ledger $W"
import json, sys
base, new = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
out = {k: v for k, v in base.items() if k not in new}
out.update(new)
json.dump(out, open(sys.argv[3], "w"))
PYEOF
  PRINTED_ALL=$RES/printed_all_$W.json; PRINTED_PREV=$RES/printed_$W.json; P=$W; PRIOR="$PRIOR,$W"
  log "WAVE_PASS $W gate $(head -c 400 $RES/gate_$W.json)"
done
log "RUN_DONE $RUN"
