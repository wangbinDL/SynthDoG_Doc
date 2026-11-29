"""Scientific comparisons require the same verified measurement contract."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_portal_p2 import (  # noqa: E402
    pilot_comparison_table,
    pilot_cross_arm_table,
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


def cross_fixture():
    return {'runs': [
        {'arm': arm, 'stages': {'one_stage': {'results': {
            'official1651': score(value, receipt_sha256=arm)}}}}
        for arm, value in [('B_synth', 84), ('C_synth_elements', 82)]],
        'cross_arm_comparisons': [{'reference': 'B_synth', 'candidate': 'C_synth_elements',
                                  'stage': 'one_stage', 'results': {'official1651': {
                                      'status': 'comparison_verified', 'reference_receipt_sha256': 'B_synth',
                                      'candidate_receipt_sha256': 'C_synth_elements', 'overall_delta': -2,
                                      'ci95': [-3, -1], 'normal_pages': 1600, 'normal_delta': -1.5}}}]}


def test_all_cross_arm_pairs_remain_visible_without_results():
    result = pilot_cross_arm_table({})
    assert result.count('待比较</span>') == 18
    assert '0.00' not in result
    assert '训练数据量、步数与计算量不同' in result
    assert '未做多重比较校正' in result


def test_cross_arm_comparison_keeps_negative_delta_and_missing_interval():
    data = cross_fixture()
    result = pilot_cross_arm_table(data)
    assert '-2.00' in result and '[-3.00, -1.00]' in result
    assert result.count('待比较</span>') == 17
    assert '共同正常非空 1,600 页：-1.50' in result
    data['cross_arm_comparisons'][0]['results']['official1651']['ci95'] = None
    result = pilot_cross_arm_table(data)
    assert '-2.00' in result and '配对区间不可用' in result


@pytest.mark.parametrize('change', ['wrong_receipt', 'wrong_direction', 'different_setting', 'duplicate'])
def test_stale_or_misassigned_cross_arm_results_cannot_be_published(change):
    data = cross_fixture()
    if change == 'wrong_receipt':
        data['cross_arm_comparisons'][0]['results']['official1651']['candidate_receipt_sha256'] = 'old-score'
    elif change == 'wrong_direction':
        data['cross_arm_comparisons'][0]['results']['official1651']['overall_delta'] = 2
    elif change == 'different_setting':
        data['runs'][1]['stages']['one_stage']['results']['official1651']['setting_id'] = '8k'
    else:
        data['cross_arm_comparisons'].append(data['cross_arm_comparisons'][0])
    with pytest.raises(ValueError):
        pilot_cross_arm_table(data)
