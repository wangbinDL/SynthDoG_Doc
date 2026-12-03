import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_page_mix import common_pages, page_mix  # noqa: E402


def test_recipe_join_ignores_crop_and_padding_but_rejects_missing_arm():
    with sqlite3.connect(':memory:') as db:
        db.executescript("""
            CREATE TABLE common_pages(record_id);
            CREATE TABLE records(id,record_id,image_sha,target_sha,family,element);
            CREATE TABLE plan(rid,arm,repeat);
            INSERT INTO common_pages VALUES ('p');
            INSERT INTO records VALUES (1,'p','im','md','synthetic','markdown'),(2,'p','im','boxes','elements','layout');
            INSERT INTO plan VALUES (1,0,0),(1,1,0),(1,2,0),(1,1,1),(2,2,0);
        """)
        assert common_pages(db, 1) == {'p': ('im', 'md')}
        db.execute('DELETE FROM plan WHERE rid=1 AND arm=0')
        with pytest.raises(ValueError, match='same original'):
            common_pages(db, 1)


def test_join_uses_content_hashes_and_preserves_missing_language_type_cells(tmp_path):
    pages = [dict(record_id='sdd:v6:' + name, name=name, source_kind='v6', doc_type=typ,
                  lang=lang, branch='scan', image_sha256=name, target_sha256=name)
             for name, lang, typ in [('book__en__one', 'en', 'book'), ('paper__ja__two', 'ja', 'paper')]]
    (tmp_path/'s.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in pages))
    spec = {'eligible_rows': 2, 'files': [{'shard': 's.parquet', 'counts': {'accepted': 2}, 'buckets': {
        'lang:en': 1, 'lang:ja': 1, 'type:book': 1, 'type:paper': 1, 'branch:scan': 2}}]}
    keys = {'sdd:v6:book__en__one': ('book__en__one', 'book__en__one')}
    result = page_mix(keys, tmp_path, spec)
    assert result['unique_training_pages'] == 1
    assert result['pages'] == {'en': {'book': 1, 'paper': 0}, 'ja': {'book': 0, 'paper': 0}}
    assert result['excluded']['ja']['paper'] == 1
    with pytest.raises(ValueError, match='Markdown differs'):
        page_mix({'sdd:v6:book__en__one': ('book__en__one', 'another target')}, tmp_path, spec)
    # Swapping the two source labels preserves the per-shard margins and both content digests.
    pages[0]['lang'], pages[1]['lang'] = pages[1]['lang'], pages[0]['lang']
    (tmp_path/'s.jsonl').write_text(''.join(json.dumps(v) + '\n' for v in pages))
    with pytest.raises(ValueError, match='frozen page ID'):
        page_mix(keys, tmp_path, spec)
