#!/bin/bash
# Exam top-up for content_v2: the new exam packs fill ~2.9 pages per document (smoke test), not the 4.0 the counts
# were sized with, so 42 per language would leave exam chunks short; jobs 42-59 are new (job (kind, i) does not depend
# on the counts). Resumable.
cd /data/code/ocr/synthdog-noreuse/synthdog_doc/scripts/content
/home/wangbin02/anaconda3/bin/python3 -u gen_packs.py --out /data/synthdog-doc/content_v2 \
  --langs en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it --counts exam=60
echo "GEN_PACKS_EXIT=$?"
