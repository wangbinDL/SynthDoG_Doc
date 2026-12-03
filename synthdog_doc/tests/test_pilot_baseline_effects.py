"""A paired interval must belong to the two checkpoints and the displayed inference stage."""
import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_portal_p2 import PILOT_STAGES, pilot_delta, table  # noqa: E402
from pilot_baseline_effects import ANALYSIS, REAL_MANIFEST, RUNTIME, baseline_effects_table  # noqa: E402


@pytest.fixture
def case(tmp_path):
    parts = dict(text_edit=1819, formula_cdm=77, table_teds=287)
    ref = dict(status='verified', stage='one_stage', overall=81., receipt_sha256='orig-score',
               checkpoint_sha256='orig-weights', dataset_sha256='images', gt_sha256='gt',
               ruler_id='ruler', setting_id='16k', pages=1883, healthy=True,
               prediction_status_counts={'ok': 1883}, metric_page_counts=parts)
    cand = dict(ref, overall=85., receipt_sha256='ft-score', checkpoint_sha256='ft-weights', healthy=False)
    def side(score):
        return dict(report_sha256=score['receipt_sha256'], stage=score['stage'], overall=score['overall'],
                    subject={'sha256': score['checkpoint_sha256']})
    paired = dict(status='comparison_verified', comparison_kind='model_at_fixed_stage', dataset='real',
                  code_sha256=ANALYSIS, overall_delta=4., reference=side(ref), candidate=side(cand),
                  reference_status_counts={'ok': 1883}, candidate_status_counts={'ok': 1883},
                  bootstrap=dict(draws=10000, seed=42, clusters=945, valid_draws=10000,
                                 draws_missing_a_component=0, ci95=[1., 7.]),
                  clustering=dict(method='source_pdf_sha256_with_document_alias_resolution', manifest_sha256=REAL_MANIFEST),
                  both_finished_nonempty=dict(pages=1883, metric_pages=parts, overall_delta=4.))
    report = dict(status='comparisons_verified', label='arm-b-v2', dataset='real', runtime_sha256=RUNTIME,
                  score_receipts={'original-v2': 'orig-score', 'arm-b-v2': 'ft-score'},
                  results={'one_stage_vs_original': paired})
    path = tmp_path / 'arm-b-v2/comparisons-real.verified.json'
    path.parent.mkdir()
    pilot = {'baselines': {'one_stage': {'results': {'real1883': ref}}},
             'runs': [{'arm': 'B_synth', 'stages': {'one_stage': {'results': {'real1883': cand}}}}]}
    return path, report, pilot


def render(path, data):
    return baseline_effects_table(data, path.parent.parent, table, pilot_delta, PILOT_STAGES)


def test_only_paired_and_published_results_are_displayed(case):
    path, report, data = case
    assert render(path, data).count('待比较') == 18
    path.write_text(json.dumps(report))
    text = render(path, data)
    assert text.count('待比较') == 17 and '+4.00 † [+1.00, +7.00]' in text
    assert '共同正常非空 1,883 页：+4.00' in text
    other = copy.deepcopy(data)
    other['runs'][0]['stages']['one_stage']['results']['real1883']['setting_id'] = '8k'
    assert '+4.00' not in render(path, other) and '待核验' in render(path, other)


@pytest.mark.parametrize('bad', ('source', 'weights', 'stage', 'subset', 'interval', 'sample', 'draws'))
def test_mixed_or_invalid_evidence_never_prints_an_interval(case, bad):
    path, report, data = case
    paired = report['results']['one_stage_vs_original']
    if bad == 'source':
        report['score_receipts']['original-v2'] = 'another-receipt'
    elif bad == 'weights':
        paired['candidate']['subject']['sha256'] = 'another-model'
    elif bad == 'stage':
        paired['candidate']['stage'] = 'two_stage'
    elif bad == 'subset':
        paired['both_finished_nonempty']['pages'] = 0
    elif bad == 'interval':
        paired['bootstrap']['ci95'] = [7, 1]
    elif bad == 'sample':
        paired['clustering']['manifest_sha256'] = 'other-pdfs'
    elif bad == 'draws':
        paired['bootstrap']['valid_draws'] = 100
        paired['bootstrap']['draws_missing_a_component'] = 9900
    path.write_text(json.dumps(report))
    text = render(path, data)
    assert text.count('待核验') == 1 and '+4.00' not in text


def test_no_common_nonempty_pages_is_not_a_zero_subset_score(case):
    path, report, data = case
    pair = report['results']['one_stage_vs_original']
    pair['both_finished_nonempty'] = dict(pages=0, metric_pages=dict(text_edit=0, formula_cdm=0, table_teds=0),
                                          overall_delta=None)
    pair['candidate_status_counts'] = {'empty': 1883}
    data['runs'][0]['stages']['one_stage']['results']['real1883']['prediction_status_counts'] = {'empty': 1883}
    path.write_text(json.dumps(report))
    assert '共同正常非空 0 页：不可计算' in render(path, data)
