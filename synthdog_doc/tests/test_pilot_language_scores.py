import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_language_scores import evaluate, real_languages, summarize  # noqa: E402


def test_subgroups_keep_metric_specific_denominators_and_measured_zero():
    data = {'text_edit': {'a': 0.0, 'b': 1.0}, 'formula_cdm': {'b': 0.0}, 'table_teds': {'b': 0.0}}
    assert summarize(data, {'a'})['overall'] is None
    assert summarize(data, {'b'})['overall'] == 0
    full = summarize(data, {'a', 'b'})
    assert full['metric_pages'] == {'text_edit': 2, 'formula_cdm': 1, 'table_teds': 1}
    assert full['overall'] == 100 * 0.5 / 3


def test_real_languages_use_manifest_not_filename_and_reject_page_reuse(tmp_path):
    p = tmp_path / 'manifest.jsonl'
    p.write_text('{"page_id":"name_mentions_en","lang":"pl"}\n{"page_id":"b.png","lang":"nl"}\n')
    pin = hashlib.sha256(p.read_bytes()).hexdigest()
    assert real_languages(['b.png', 'name_mentions_en.jpg'], p, pin) == {
        'b.png': 'nl', 'name_mentions_en.jpg': 'pl'}
    with pytest.raises(ValueError, match='reused'):
        real_languages(['name_mentions_en.jpg', 'name_mentions_en.tiff', 'b.png'], p, pin)
    with pytest.raises(ValueError, match='differ'):
        real_languages(['name_mentions_en.jpg'], p, pin)
    p.write_text(p.read_text() + '{"page_id":"b","lang":"en"}\n')
    with pytest.raises(ValueError, match='changed'):
        real_languages(['b.png'], p, pin)
    with pytest.raises(ValueError, match='ambiguous'):
        real_languages(['b.png'], p, hashlib.sha256(p.read_bytes()).hexdigest())


def test_same_full_score_cannot_hide_reassigned_formula_pages(tmp_path):
    """If both runs get every formula right, the full means cannot detect a swapped page."""
    def save(path, obj):
        raw = json.dumps(obj).encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    pages = [('book.png', 'en'), ('tijd.png', 'nl'), ('czas.png', 'pl')]
    gt = tmp_path / 'gt.json'
    gt_pin = save(gt, [{'page_info': {'image_path': p, 'page_attribute': {'sdd_lang': lang}}}
                       for p, lang in pages])
    stages = ('one_stage', 'two_stage')
    contract = {'datasets': {'synthetic': {'gt': str(gt), 'gt_sha256': gt_pin, 'pages': 3}},
                'settings': {s: {'setting_id': s} for s in stages}}
    plan = {'split': 'synthetic', 'outside_languages': ['nl', 'pl'],
            'groups': {'in_common_recipe': 1, 'nl_pl': 2}, 'scope': 'test',
            'frozen_contract_sha256': save(tmp_path / 'eval_contract_v2_frozen.json', contract),
            'recipe_mix_sha256': save(tmp_path / 'mix.json', {'languages': ['en']})}
    receipt_path = tmp_path / 'eval' / 'model' / 'scores-synthetic.verified.json'
    receipt_path.parent.mkdir(parents=True)
    rows = {'text_edit': {p: 0.0 for p, _ in pages}, 'table_teds': {p: 1.0 for p, _ in pages},
            'formula_cdm': {'book.png': 1.0}}
    results = {}
    for stage in stages:
        path = tmp_path / (stage + '.json')
        results[stage] = {'name': stage, 'status': 'verified', 'gt_sha256': gt_pin, 'pages': 3,
                          'setting_id': stage, 'ruler_id': 'r', 'page_metrics': str(path),
                          'page_metrics_sha256': save(path, rows), 'healthy': True, 'overall': 100.0,
                          'text_edit': 0.0, 'formula_cdm': 1.0, 'table_teds': 1.0,
                          'metric_page_counts': {'text_edit': 3, 'formula_cdm': 1, 'table_teds': 3}}
    receipt = {'status': 'verified', 'label': 'model', 'dataset': 'synthetic', 'results': results}
    plan['score_receipts'] = {'model': save(receipt_path, receipt)}
    before = evaluate(tmp_path, tmp_path / 'mix.json', plan)
    assert before['results']['model']['two_stage']['nl_pl']['overall'] is None

    # Staged copies can replace inaccessible storage, but only byte for byte.
    cache = tmp_path / 'metric-cache'
    cache.mkdir()
    staged = cache / results['one_stage']['page_metrics_sha256']
    staged.write_bytes((tmp_path / 'one_stage.json').read_bytes())
    gt_copy = tmp_path / 'alternate-gt.json'
    gt_copy.write_bytes(gt.read_bytes())
    assert evaluate(tmp_path, tmp_path / 'mix.json', plan, gt_copy=gt_copy, metric_cache=cache) == before
    staged.write_bytes(staged.read_bytes() + b' ')
    with pytest.raises(ValueError, match='different evidence'):
        evaluate(tmp_path, tmp_path / 'mix.json', plan, gt_copy=gt_copy, metric_cache=cache)

    rows['formula_cdm'] = {'tijd.png': 1.0}
    results['two_stage']['page_metrics_sha256'] = save(tmp_path / 'two_stage.json', rows)
    plan['score_receipts']['model'] = save(receipt_path, receipt)
    with pytest.raises(ValueError, match='different or invalid metric population'):
        evaluate(tmp_path, tmp_path / 'mix.json', plan)
