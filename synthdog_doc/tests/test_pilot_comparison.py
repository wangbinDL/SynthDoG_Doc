"""Scientific comparisons require the same verified measurement contract."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_portal_p2 import (  # noqa: E402
    pilot_comparison_table,
    pilot_delta,
    pilot_stage_comparison_table,
)


def score(overall=80.0, **changes):
    return dict({'overall': overall, 'status': 'verified', 'pages': 1651,
                 'dataset_sha256': 'images-v1', 'gt_sha256': 'gt-v1',
                 'ruler_id': 'scorer-v1', 'setting_id': 'inference-16k',
                 'stage': 'one_stage'}, **changes)


def test_delta_requires_matching_completed_contract():
    assert pilot_delta(score(82.0), score()) == 2.0


@pytest.mark.parametrize('key,value', [
    ('dataset_sha256', 'images-v2'), ('gt_sha256', 'gt-v2'),
    ('ruler_id', 'scorer-v2'), ('setting_id', 'inference-8k'),
    ('stage', 'two_stage'), ('pages', 1980), ('status', 'scoring'),
    ('setting_id', None), ('overall', float('nan')),
])
def test_different_or_unknown_contract_has_no_delta(key, value):
    changed = score(82.0)
    changed[key] = value
    assert pilot_delta(changed, score()) is None


def test_matrix_contains_two_baselines_and_both_stages_of_every_recipe():
    result = pilot_comparison_table({'runs': [
        {'label': label, 'status': '核验中'} for label in ('A', 'B', 'C')]})
    assert result.count('<tr>') == 9  # Header + two original + six trained rows.
    assert result.count('待测</span>') == 24
    assert result.count('原始 Qwen3.5-4B') == 2
    assert '0.00' not in result


def test_two_stage_delta_uses_only_two_stage_reference():
    data = {'baselines': {
        'one_stage': {'results': {'official1651': score(10.0)}},
        'two_stage': {'results': {'official1651': score(80.0, stage='two_stage')}},
    }, 'runs': [{'label': 'C', 'stages': {
        'two_stage': {'results': {'official1651': score(83.0, stage='two_stage')}}}}]}
    result = pilot_comparison_table(data)
    assert '(+3.00)' in result and '(+73.00)' not in result


def test_raw_score_is_not_published_and_wrong_stage_is_rejected():
    data = {'baselines': {'one_stage': {'results': {
        'official1651': score(99.0, status='scoring')}}}}
    assert '99.00' not in pilot_comparison_table(data)
    data['baselines']['one_stage']['results']['official1651'] = score(stage='two_stage')
    with pytest.raises(ValueError, match='wrong inference stage'):
        pilot_comparison_table(data)


def test_stage_interval_is_bound_to_current_score_receipts():
    data = {'baselines': {
        'one_stage': {'results': {'official1651': score(80, receipt_sha256='receipt')}},
        'two_stage': {'results': {'official1651': score(83, stage='two_stage', receipt_sha256='receipt')}},
    }, 'stage_comparisons': [{'model': 'original-v2', 'label': '原始模型', 'results': {
        'official1651': {'status': 'comparison_verified', 'receipt_sha256': 'receipt',
                         'overall_delta': 3, 'ci95': [1, 5],
                         'normal_pages': 1500, 'normal_delta': -0.5}}}]}
    result = pilot_stage_comparison_table(data)
    assert '+3.00' in result and '[+1.00, +5.00]' in result
    assert '共同正常非空 1,500 页：-0.50' in result
    assert '不是全量差距的因果解释' in result
    data['baselines']['two_stage']['results']['official1651']['healthy'] = False
    assert '+3.00 †' in pilot_stage_comparison_table(data)
    paired = data['stage_comparisons'][0]['results']['official1651']
    paired['normal_delta'] = None
    assert '分项不足，未计算' in pilot_stage_comparison_table(data)
    paired['normal_delta'] = float('nan')
    with pytest.raises(ValueError, match='normal-page score'):
        pilot_stage_comparison_table(data)
    paired.update(normal_delta=0, normal_pages=1652)
    with pytest.raises(ValueError, match='normal-page population'):
        pilot_stage_comparison_table(data)
    paired.update(normal_delta=-0.5, normal_pages=1500)
    data['stage_comparisons'][0]['results']['official1651']['receipt_sha256'] = 'stale-receipt'
    with pytest.raises(ValueError, match='published scores'):
        pilot_stage_comparison_table(data)
