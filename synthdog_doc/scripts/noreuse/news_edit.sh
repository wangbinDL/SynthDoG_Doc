#!/bin/bash
# LLM news editing for content_v2 (GPT-6.1-Sol paygo, low, batches of 4, 4 req/s); resumable (skips edited _idx).
# Per-language n: articles needed for ~1,750 usable stories (pilot demand: 14 offered per newspaper page + magazine pages;
# yield by URL class measured on the first 38k edits).
cd /data/code/ocr/synthdog-noreuse/synthdog_doc/scripts/content
/home/wangbin02/anaconda3/bin/python3 -u news_edit.py --pool /data/synthdog-doc/content_v2/news_pool \
  --out /data/synthdog-doc/content_v2 \
  --langs en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it --n 2500 \
  --n-lang en=1900,zh-Hans=3250,hi=1850,es=1900,ar=1800,fr=2050,bn=1850,pt=1900,id=1850,ur=2050,ru=2300,de=3000,ja=2950,vi=2100,ko=1850,zh-Hant=1950,tr=1900,fa=1950,th=1900,it=1950 \
  --batch 4 --workers 48 --rps 3.5
echo "NEWS_EDIT_EXIT=$?"
