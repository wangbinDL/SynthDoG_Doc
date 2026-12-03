#!/bin/bash
# Photos (strict relevance) and paper / report consistency enrichment for content_v2 (Sol paygo, paced).
# Resumable: records carry the pack id (_pid); finished items are skipped.
set -u
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
PY=/home/wangbin02/anaconda3/bin/python3
C=/data/synthdog-doc/content_v2
M=gpt-6.1-sol-pretrain-paygo
LANGS=en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it
# ppt photos use the plain rule (as the legacy decks); the others the strict relevance rule
$PY -u -m synthdog_doc.photo_assign --kind ppt --content $C --model $M --rps 1.0 --workers 16 --langs $LANGS &
$PY -u -m synthdog_doc.photo_assign --kind feature --content $C --model $M --rps 1.0 --workers 16 --strict --langs $LANGS &
$PY -u -m synthdog_doc.photo_assign --kind lesson --content $C --model $M --rps 1.0 --workers 16 --strict --langs $LANGS &
$PY -u -m synthdog_doc.pack_enrich --kind paper --content $C --model $M --rps 0.5 --workers 24 --langs $LANGS &
$PY -u -m synthdog_doc.pack_enrich --kind report --content $C --model $M --rps 0.5 --workers 24 --langs $LANGS &
wait
echo "ENRICH_ALL_EXIT"
