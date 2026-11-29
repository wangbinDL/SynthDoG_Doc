#!/bin/bash
# News photo assignment for content_v2 (strict relevance rule, as the legacy news photos); resumable.
set -u
cd /data/code/ocr/synthdog-noreuse/synthdog_doc
/home/wangbin02/anaconda3/bin/python3 -u -m synthdog_doc.photo_assign --kind news --strict \
  --content /data/synthdog-doc/content_v2 --model gpt-6.1-sol-pretrain-paygo --rps ${RPS:-4.0} --workers ${WORKERS:-32} \
  --langs en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it
echo "PHOTOS_NEWS_EXIT=$?"
