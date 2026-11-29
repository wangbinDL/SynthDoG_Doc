#!/bin/bash
# New content packs for content_v2 (20 languages; counts = plan_stream.py need for 111 pages/type x 1.15 reserve).
# paper: DeepSeek-v4.1-Flash, falls back to Sol paygo while DeepSeek answers 503; other kinds: Sol paygo low.
# Resumable: skips (kind, _idx) already written.
cd /data/code/ocr/synthdog-noreuse/synthdog_doc/scripts/content
/home/wangbin02/anaconda3/bin/python3 -u gen_packs.py --out /data/synthdog-doc/content_v2 \
  --langs en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it \
  --counts paper=69,exam=42,ppt=18,report=49,lesson=56,feature=38
echo "GEN_PACKS_EXIT=$?"
