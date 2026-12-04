import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_decode_work import audit  # noqa: E402


def write(p, value, lines=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = (''.join(json.dumps(v) + '\n' for v in value) if lines else json.dumps(value)).encode()
    p.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.fixture
def files(tmp_path):
    cfg, pred, receipts = tmp_path/'contract', tmp_path/'jfs'/'arm', tmp_path/'local'/'arm'
    stages = ('one_stage', 'two_stage')
    pages = [dict(name=f'{i}.png', record_id=f'r{i}', page_id=i, dataset='real') for i in range(2)]
    contract = write(cfg/'MANIFEST.json', dict(status='frozen', total_pages=2,
                     population_sha256=write(cfg/'pages.jsonl', pages, True),
                     datasets={'real': {'gt_sha256': 'GT', 'pages': 2}},
                     settings={stage: {'setting_id': stage} for stage in stages}))
    identity = dict(subject={'sha256': 'same-weights'}, label='arm', contract_sha256=contract)
    write(pred/'RUN.json', dict(identity, gpus=['H800'] * 8))
    results, scores = {}, {}
    for stage in stages:
        rows = [dict(record_id=p['name'], image_id=i, source_record_id=p['record_id'],
                     status='ok', pred_markdown='abc', n_tokens=20) for i, p in enumerate(pages)]
        states = {'ok': 2}
        if stage == 'two_stage':
            # One page yields no crop; its layout still used tokens. The assembly
            # carries a different n_tokens field which must not be counted again.
            rows[0].update(layout_tokens=9, crop_tokens=5, n_tokens=99)
            rows[1].update(layout_tokens=8, crop_tokens=0, n_tokens=0, pred_markdown='', status='empty')
            states = {'ok': 1, 'empty': 1}
        f = pred/'real'/(stage + '.jsonl')
        h = write(f, rows, True)
        results[stage] = {'real': dict(raw=str(f), pages=2, status_counts=states, sha256=h, setting_id=stage)}
        scores[stage] = dict(stage=stage, status='verified', subject=identity['subject'], gt_sha256='GT',
                             setting_id=stage, prediction_sha256=h, prediction_status_counts=states, pages=2)
    done = dict(identity, status='inference_complete', results=results)
    for folder in (pred, receipts):
        write(folder/'DONE.json', done)
    write(receipts/'scores-real.verified.json', dict(status='verified', dataset='real', label='arm', results=scores))
    for i in range(8):
        shard = pred/f'shard{i}'
        write(shard/'layout.jsonl', [dict(record_id=f'r{i}', n_tokens=9-i)] if i in (0, 1) else [], True)
        write(shard/'crops.input.jsonl', [dict(record_id='r0#0#text')] if i == 0 else [], True)
        write(shard/'recognized.jsonl', [dict(record_id='r0#0#text', n_tokens=5)] if i == 0 else [], True)
    return cfg, pred, receipts


def test_empty_assembly_still_costs_layout_tokens_and_assembly_is_not_another_model_call(files):
    assert audit(*files)['counts']['real'] == {
        'pages': 2, 'direct_output_tokens': 40, 'layout_output_tokens': 17, 'crop_output_tokens': 5,
        'crop_inputs': 1, 'nonempty_two_stage_pages': 1}


def test_equal_total_but_generated_tokens_attributed_to_another_page(files):
    _, pred, _ = files
    for i in (0, 1):
        write(pred/f'shard{i}'/'layout.jsonl', [dict(record_id=f'r{i}', n_tokens=8+i)], True)
    with pytest.raises(ValueError, match='layout count or page'):
        audit(*files)


def test_unscored_prediction_edit_cannot_change_report(files):
    _, pred, _ = files
    f = pred/'real'/'one_stage.jsonl'
    f.write_text(f.read_text().replace('"n_tokens": 20', '"n_tokens": 21', 1))
    with pytest.raises(ValueError, match='final predictions differ'):
        audit(*files)
