import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_pilot_scores import clusters_for, compatible, paired_analysis  # noqa: E402


def fixture():
    reference = {'text_edit': {'p1': .3, 'p2': .3}, 'formula_cdm': {'p1': .5}, 'table_teds': {'p2': .1}}
    candidate = {'text_edit': {'p1': .1, 'p2': .1}, 'formula_cdm': {'p1': .5}, 'table_teds': {'p2': .4}}
    return reference, candidate


def test_component_denominators_and_truncation_contributions_remain_distinct():
    reference, candidate = fixture()
    result = paired_analysis(reference, candidate, {'p1': 'ok', 'p2': 'truncated'},
                             {'p1': 'ok', 'p2': 'ok'}, {'p1': 'd1', 'p2': 'd2'}, draws=100)
    assert result['overall_delta'] == pytest.approx(100 / 6)
    assert sum(v['contribution_to_full_delta'] for v in result['truncation_strata'].values()) == pytest.approx(100 / 6)
    assert result['both_finished_nonempty']['overall_delta'] is None  # No table in this subset.
    assert result['both_finished_nonempty']['contribution_to_full_delta'] == pytest.approx(10 / 3)


def test_missing_metric_pages_cannot_be_silently_intersected():
    reference, candidate = fixture()
    candidate['text_edit'].pop('p2')
    with pytest.raises(ValueError, match='denominators differ'):
        paired_analysis(reference, candidate, {'p1': 'ok', 'p2': 'ok'},
                        {'p1': 'ok', 'p2': 'ok'}, {'p1': 'd1', 'p2': 'd2'}, draws=100)


def test_identical_pairs_have_zero_paired_uncertainty():
    metrics = {part: {'p1': .2, 'p2': .8, 'p3': .6} for part in ('text_edit', 'formula_cdm', 'table_teds')}
    status = dict.fromkeys(['p1', 'p2', 'p3'], 'ok')
    result = paired_analysis(metrics, metrics, status, status, {'p1': 'd1', 'p2': 'd1', 'p3': 'd2'}, draws=100)
    assert result['bootstrap']['ci95'] == [0, 0]
    assert result['bootstrap']['clusters'] == 2


def test_stage_comparison_holds_checkpoint_and_contract_fixed():
    score = {'dataset_sha256': 'data', 'gt_sha256': 'gt', 'ruler_id': 'ruler', 'pages': 3,
             'stage': 'one_stage', 'setting_id': 'setting1', 'subject': {'sha256': 'ckpt'}}
    inputs = {'contract_sha256': 'contract'}
    two = copy.deepcopy(score)
    two.update(stage='two_stage', setting_id='setting2')
    assert compatible(score, two, inputs, inputs) == 'stage_at_fixed_model'
    two['subject']['sha256'] = 'another-model'
    with pytest.raises(ValueError, match='checkpoint fixed'):
        compatible(score, two, inputs, inputs)
    two = dict(score, setting_id='different-generation')
    with pytest.raises(ValueError, match='generation settings'):
        compatible(score, two, inputs, inputs)


def write_real_manifest(tmp_path, rows):
    path = tmp_path / 'manifest.jsonl'
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    return path


def test_real_document_aliases_cannot_create_false_bootstrap_clusters(tmp_path):
    path = write_real_manifest(tmp_path, [
        {'page_id': 'p1', 'doc_id': 'doc-A', 'pdf_sha256': 'a' * 64},
        {'page_id': 'p2', 'doc_id': 'doc-A'},
    ])
    clusters, info = clusters_for(['p1.png', 'p2.png'], 'real', path)
    assert clusters['p1.png'] == clusters['p2.png']
    assert info['resolved_hashless_pages_in_manifest'] == 1
    reference, candidate = fixture()
    status = {'p1': 'ok', 'p2': 'ok'}
    with pytest.raises(ValueError, match='at least two clusters'):
        paired_analysis(reference, candidate, status, status,
                        {Path(page).stem: doc for page, doc in clusters.items()}, draws=100)


def test_real_document_conflicting_hashes_are_rejected(tmp_path):
    path = write_real_manifest(tmp_path, [
        {'page_id': 'p1', 'doc_id': 'doc-A', 'pdf_sha256': 'a' * 64},
        {'page_id': 'p2', 'doc_id': 'doc-A', 'pdf_sha256': 'b' * 64},
    ])
    with pytest.raises(ValueError, match='conflicting PDF hashes'):
        clusters_for(['p1.png', 'p2.png'], 'real', path)


def test_real_hash_and_document_id_are_distinct_namespaces(tmp_path):
    path = write_real_manifest(tmp_path, [
        {'page_id': 'p1', 'doc_id': 'a' * 64},
        {'page_id': 'p2', 'pdf_sha256': 'a' * 64},
        {'page_id': 'p3', 'pdf_sha256': 'a' * 64, 'doc_id': 'another-document'},
    ])
    clusters, _ = clusters_for(['p1.png', 'p2.png', 'p3.png'], 'real', path)
    assert clusters['p1.png'] != clusters['p2.png']
    assert clusters['p2.png'] == clusters['p3.png']


def test_real_page_aliases_cannot_silently_collapse_different_images(tmp_path):
    path = write_real_manifest(tmp_path, [{'page_id': 'p1', 'doc_id': 'doc-A'}])
    with pytest.raises(ValueError, match='same manifest page'):
        clusters_for(['p1.png', 'p1.jpg'], 'real', path)
    path = write_real_manifest(tmp_path, [{'page_id': 'doc.page1', 'doc_id': 'doc-A'},
                                         {'page_id': 'doc.page2', 'doc_id': 'doc-B'}])
    clusters, _ = clusters_for(['doc.page1', 'doc.page2'], 'real', path)
    assert clusters['doc.page1'] != clusters['doc.page2']


def test_missing_contract_or_checkpoint_cannot_make_comparisons_compatible():
    score = {'dataset_sha256': 'data', 'gt_sha256': 'gt', 'ruler_id': 'ruler', 'pages': 3,
             'stage': 'one_stage', 'setting_id': 'setting1', 'subject': {'sha256': ''}}
    two = dict(score, stage='two_stage')
    with pytest.raises(ValueError, match='frozen evaluation contracts'):
        compatible(score, two, {'contract_sha256': ''}, {'contract_sha256': ''})
    with pytest.raises(ValueError, match='checkpoint fixed'):
        compatible(score, two, {'contract_sha256': 'contract'}, {'contract_sha256': 'contract'})
