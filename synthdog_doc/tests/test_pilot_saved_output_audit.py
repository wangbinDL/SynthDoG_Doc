import collections
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from audit_pilot_saved_outputs import audit  # noqa: E402


def write(path, value, jsonl=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = ''.join(json.dumps(row) + '\n' for row in value) if jsonl else json.dumps(value)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def fixture(root):
    contract, reference, candidate = (root / name for name in ('contract', 'original-v2', 'arm-c-v2'))
    pages = [{'record_id': f'p{i}', 'name': f'page{i}.png', 'page_id': f'image{i}',
              'dataset': dataset, 'image': f'/frozen/image{i}.png'}
             for i, dataset in enumerate(('official', 'official', 'synthetic', 'real'))]
    prompts = {name: name + ' instruction' for name in ('markdown', 'layout', 'text', 'formula', 'table')}
    manifest = {
        'status': 'frozen', 'total_pages': 4, 'prompts': prompts,
        'datasets': {name: {'pages': count} for name, count in collections.Counter(
            page['dataset'] for page in pages).items()},
        'settings': {stage: {'setting_id': stage} for stage in ('one_stage', 'two_stage')},
        'population_sha256': write(contract / 'pages.jsonl', pages, True),
    }
    contract_sha = write(contract / 'MANIFEST.json', manifest)
    final = {stage: collections.defaultdict(list) for stage in ('one_stage', 'two_stage')}
    for slot in range(2):
        selected = pages[slot::2]
        direct, layout, assembled, crops, recognized = [], [], [], [], []
        for task, prompt in (('direct', 'markdown'), ('layout', 'layout')):
            requests = [{'record_id': p['record_id'], 'images': [p['image']],
                         'messages': [{'role': 'user', 'content': '<image>' + prompts[prompt]}]}
                        for p in selected]
            for folder in (reference, candidate):
                write(folder / f'shard{slot}' / (task + '.input.jsonl'), requests, True)
        for page in selected:
            rid = page['record_id']
            direct.append({'record_id': rid, 'response': rid, 'finish_reason': 'stop', 'n_tokens': 5})
            layout.append({'record_id': rid, 'response': rid if rid == 'p1' else '[{"bbox": []}]',
                           'finish_reason': 'stop', 'n_tokens': 6})
            tasks = {'p0': ('text', 'formula'), 'p1': (), 'p2': ('table',), 'p3': ('text',)}[rid]
            for index, task in enumerate(tasks):
                key = f'{rid}#{index}#{task}'
                crops.append({'record_id': key, 'images': ['/old/tmpfs/crop.png'],
                              'messages': [{'role': 'user', 'content': '<image>' + prompts[task]}]})
                recognized.append({'record_id': key, 'response': '' if rid == 'p3' else task,
                                   'finish_reason': 'length' if task == 'formula' else 'stop', 'n_tokens': 3})
            response = 'assembled ' + rid if rid in ('p0', 'p2') else ''
            assembled.append({'record_id': rid, 'response': response})
            common = {'record_id': page['name'], 'source_record_id': rid, 'image_id': page['page_id']}
            final['one_stage'][page['dataset']].append({
                **common, 'response': rid, 'pred_markdown': rid, 'status': 'ok'})
            final['two_stage'][page['dataset']].append({
                **common, 'response': response, 'pred_markdown': response,
                'status': 'truncated' if rid == 'p0' else ('ok' if response else 'empty'),
                'layout_finish_reason': 'stop', 'layout_tokens': 6,
                'crop_tokens': len(tasks) * 3, 'truncated_crops': int(rid == 'p0')})
        for name, rows in [('direct', direct), ('layout', layout), ('assembled', assembled),
                           ('crops.input', crops), ('recognized', recognized)]:
            write(candidate / f'shard{slot}' / (name + '.jsonl'), rows, True)
    done = {'status': 'inference_complete', 'label': candidate.name, 'contract_sha256': contract_sha,
            'subject': {'sha256': 'recorded-model-hash'}, 'results': {}}
    for stage, groups in final.items():
        done['results'][stage] = {}
        for name, rows in groups.items():
            path = candidate / name / (stage + '.jsonl')
            done['results'][stage][name] = {
                'pages': len(rows), 'setting_id': stage, 'raw': str(path),
                'status_counts': dict(collections.Counter(row['status'] for row in rows)),
                'sha256': write(path, rows, True)}
    write(candidate / 'DONE.json', done)
    write(reference / 'DONE.json', {**done, 'label': reference.name})
    return contract, reference, candidate


def rewrite_lines(path, change):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    change(rows)
    write(path, rows, True)


def test_empty_pages_and_truncated_crops_are_kept_in_their_denominators(tmp_path):
    result = audit(*fixture(tmp_path), shards=2)
    official = result['counts']['official']
    assert official['pages'] == 2
    assert official['pages_with_requested_crops'] == 1
    assert official['requested_crops'] == 2
    assert official['truncated_crops'] == official['two_stage_truncated'] == 1
    assert official['two_stage_empty'] == 1
    assert result['counts']['real']['requested_crops'] == 1
    assert result['counts']['real']['nonempty_recognized_crops'] == 0
    assert result['counts']['real']['two_stage_empty'] == 1


@pytest.mark.parametrize('file', ['direct.jsonl', 'layout.jsonl', 'crops.input.jsonl', 'recognized.jsonl'])
def test_duplicate_rows_cannot_be_hidden_by_dictionary_indexing(tmp_path, file):
    paths = fixture(tmp_path)
    rewrite_lines(paths[2] / 'shard0' / file, lambda rows: rows.append(rows[0]))
    with pytest.raises(ValueError, match='duplicate record'):
        audit(*paths, shards=2)


def test_same_count_but_wrong_page_is_rejected(tmp_path):
    paths = fixture(tmp_path)
    rewrite_lines(paths[2] / 'shard0/direct.jsonl', lambda rows: rows[0].update(record_id='other-page'))
    with pytest.raises(ValueError, match='population differs'):
        audit(*paths, shards=2)


def test_equal_requests_are_still_checked_against_the_frozen_prompt(tmp_path):
    paths = fixture(tmp_path)
    for folder in paths[1:]:
        rewrite_lines(folder / 'shard0/layout.input.jsonl',
                      lambda rows: rows[0]['messages'][0].update(content='wrong prompt'))
    with pytest.raises(ValueError, match='frozen contract'):
        audit(*paths, shards=2)


def test_raw_output_changes_cannot_be_mistaken_for_scored_output(tmp_path):
    paths = fixture(tmp_path)
    rewrite_lines(paths[2] / 'shard0/assembled.jsonl', lambda rows: rows[0].update(response='changed'))
    with pytest.raises(ValueError, match='completed prediction'):
        audit(*paths, shards=2)
    rewrite_lines(paths[2] / 'official/two_stage.jsonl', lambda rows: rows[0].update(response='changed'))
    with pytest.raises(ValueError, match='bytes changed after completion'):
        audit(*paths, shards=2)


def test_incomplete_recognition_cannot_look_like_zero_crops(tmp_path):
    paths = fixture(tmp_path)
    rewrite_lines(paths[2] / 'shard0/recognized.jsonl', lambda rows: rows.pop())
    with pytest.raises(ValueError, match='population differs'):
        audit(*paths, shards=2)


def test_accounting_and_setting_changes_are_rejected(tmp_path):
    paths = fixture(tmp_path)
    rewrite_lines(paths[2] / 'shard0/recognized.jsonl', lambda rows: rows[0].update(n_tokens=30))
    with pytest.raises(ValueError, match='accounting differs'):
        audit(*paths, shards=2)
    done_path = paths[2] / 'DONE.json'
    done = json.loads(done_path.read_text())
    done['results']['one_stage']['official']['setting_id'] = 'different'
    write(done_path, done)
    with pytest.raises(ValueError, match='setting or page count differs'):
        audit(*paths, shards=2)


def test_duplicate_json_object_keys_cannot_silently_override_a_request(tmp_path):
    paths = fixture(tmp_path)
    path = paths[2] / 'shard0/direct.input.jsonl'
    # json.dumps would erase this corruption, so inject the raw duplicate field.
    path.write_text(path.read_text().replace('"record_id": "p0"',
                                           '"record_id": "wrong", "record_id": "p0"', 1))
    with pytest.raises(ValueError, match='duplicate JSON object key'):
        audit(*paths, shards=2)


@pytest.mark.parametrize('images', [None, [], [''], ['first.png', 'second.png']])
def test_missing_or_ambiguous_crop_image_references_are_rejected(tmp_path, images):
    paths = fixture(tmp_path)

    def change(rows):
        if images is None:
            rows[0].pop('images')
        else:
            rows[0]['images'] = images

    rewrite_lines(paths[2] / 'shard0/crops.input.jsonl', change)
    with pytest.raises(ValueError, match='exactly one nonempty image reference'):
        audit(*paths, shards=2)
