"""Keep ordered source blocks from becoming long task curricula after freezing."""
import collections
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from freeze_pilot_recipes import TRAIN_SCHEMA, finish_bucket  # noqa: E402
from prepare_pilot_synthetic import file_sha  # noqa: E402
from remix_pilot_recipe import shuffle_fragment  # noqa: E402


def test_full_fragment_permutations_preserve_payloads_and_break_synchronized_task_blocks(tmp_path):
    source, output = tmp_path / 'source', tmp_path / 'output'
    source.mkdir()
    output.mkdir()
    tasks = ['layout', 'markdown', 'text', 'formula', 'table']
    expected = {}
    pieces = []
    for source_id in range(4):
        rows = []
        for index in range(1600):
            task = tasks[index // 320]
            oid = f'0:{source_id}:{index}:0'
            row = {'record_id': oid, 'source_record_id': oid, 'is_tail_repeat': index == 0,
                   'occurrence_id': oid, 'element': task,
                   'images': [{'bytes': ('image-for-' + oid).encode(), 'path': None}],
                   'messages': [{'role': 'user', 'content': 'task ' + task},
                                {'role': 'assistant', 'content': 'target ' + oid}]}
            rows.append(row)
            expected[oid] = row
        path = f'fragment-{source_id}.parquet'
        pq.write_table(pa.Table.from_pylist(rows, schema=TRAIN_SCHEMA), source / path, row_group_size=8)
        item = {'arm': 0, 'bucket': 0, 'path': path, 'rows': len(rows), 'sha256': file_sha(source / path)}
        spec = (str(source), str(output), item, 'parent-identity', 42, 8 * 1024**3)
        result = shuffle_fragment(spec)
        assert result == shuffle_fragment(spec)  # Verified completion is reused.
        receipt = json.loads((output / path).with_suffix('.permutation.json').read_text())
        assert receipt['all_payloads_read_back_equal']
        pieces.append(result)
    merged = finish_bucket((0, 0, pieces, str(output)))
    actual = {}
    for item in merged['files']:
        rows = pq.read_table(output / item['path']).to_pylist()
        counts = collections.Counter(row['element'] for row in rows)
        assert set(counts) == set(tasks)
        assert min(counts.values()) > len(rows) * 0.08
        assert max(counts.values()) < len(rows) * 0.35
        for row in rows:
            assert row['occurrence_id'] not in actual
            actual[row['occurrence_id']] = row
    assert actual == expected
    # finish_bucket owns canonical source ordering. Process completion order
    # must not change a resumed build's bytes or occurrence order.
    reordered = tmp_path / 'reversed_completion_order'
    reordered.mkdir()
    for piece in pieces:
        (reordered / piece['path']).hardlink_to(output / piece['path'])
    repeated = finish_bucket((0, 0, list(reversed(pieces)), str(reordered)))
    assert [item['sha256'] for item in merged['files']] == [item['sha256'] for item in repeated['files']]


def test_fragment_bound_fails_before_materializing_images(tmp_path):
    path = tmp_path / 'oversized.parquet'
    row = {'record_id': 'r', 'source_record_id': 'r', 'is_tail_repeat': False,
           'occurrence_id': 'o', 'element': 'text',
           'images': [{'bytes': b'large-image', 'path': None}], 'messages': []}
    pq.write_table(pa.Table.from_pylist([row], schema=TRAIN_SCHEMA), path)
    item = {'arm': 0, 'bucket': 0, 'path': path.name, 'rows': 1, 'sha256': file_sha(path)}
    with pytest.raises(ValueError, match='Parquet metadata byte limit'):
        shuffle_fragment((str(tmp_path), str(tmp_path / 'output'), item, 'parent', 42, 1))
    assert not (tmp_path / 'output' / path.name).exists()
