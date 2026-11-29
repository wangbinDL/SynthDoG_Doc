"""Compare verified page scores without rerunning or modifying the OCR scorer.

Run on a CPU worker. Cluster-paired intervals describe evaluation sampling only;
they do not measure training-seed or repeated-inference variation.
"""
import argparse
import collections
import json
import math
import os
import re
import statistics
from pathlib import Path

import numpy as np

from freeze_pilot_eval import sha_file

PARTS = ('text_edit', 'formula_cdm', 'table_teds')
SIGNS = {'text_edit': -1, 'formula_cdm': 1, 'table_teds': 1}


def compatible(reference, candidate, reference_inputs, candidate_inputs):
    for key in ('dataset_sha256', 'gt_sha256', 'ruler_id', 'pages'):
        if not reference.get(key) or reference[key] != candidate.get(key):
            raise ValueError('comparison identity mismatch: ' + key)
    if (not reference_inputs.get('contract_sha256') or
            reference_inputs['contract_sha256'] != candidate_inputs.get('contract_sha256')):
        raise ValueError('different frozen evaluation contracts')
    if reference['stage'] == candidate['stage']:
        if not reference.get('setting_id') or reference['setting_id'] != candidate.get('setting_id'):
            raise ValueError('different generation settings')
        return 'model_at_fixed_stage'
    if (not reference['subject'].get('sha256') or
            reference['subject']['sha256'] != candidate['subject'].get('sha256')):
        raise ValueError('a stage comparison must hold the model checkpoint fixed')
    return 'stage_at_fixed_model'


def load_side(report_path, inputs_path, stage):
    report, inputs = (json.loads(path.read_text()) for path in (report_path, inputs_path))
    if report['status'] != 'verified' or report['inputs_sha256'] != sha_file(inputs_path):
        raise ValueError('unverified report or changed scoring inputs')
    score = report['results'][stage]
    if score['status'] != 'verified' or score['stage'] != stage or score['inputs_sha256'] != report['inputs_sha256']:
        raise ValueError('stage result does not belong to this verified report')
    path = Path(score['page_metrics'])
    if sha_file(path) != score['page_metrics_sha256']:
        raise ValueError('page metrics changed after scoring verification')
    metric = json.loads(path.read_text())
    if set(metric) != set(PARTS):
        raise ValueError('unknown score components')
    for part in PARTS:
        if (not metric[part] or len(metric[part]) != score['metric_page_counts'][part] or
                not all(type(v) in (int, float) and math.isfinite(v) for v in metric[part].values()) or
                not math.isclose(statistics.mean(metric[part].values()), score[part], abs_tol=1e-9)):
            raise ValueError('component scores do not reproduce the accepted report')
    reconstructed = (1 - score['text_edit'] + score['formula_cdm'] + score['table_teds']) * 100 / 3
    if not math.isclose(reconstructed, score['overall'], abs_tol=1e-9):
        raise ValueError('overall does not reproduce the accepted report')
    prediction = inputs['predictions'][stage]
    raw = Path(prediction['raw'])
    if sha_file(raw) != prediction['sha256'] or prediction['sha256'] != score['prediction_sha256']:
        raise ValueError('prediction identity changed')
    statuses = {}
    with raw.open() as stream:
        for line in stream:
            row = json.loads(line)
            name = Path(row['record_id']).name
            if name in statuses or row.get('status') not in ('ok', 'empty', 'truncated'):
                raise ValueError('duplicate prediction page or invalid completion status')
            statuses[name] = row['status']
    if len(statuses) != score['pages'] or any(not set(metric[p]) <= set(statuses) for p in PARTS):
        raise ValueError('scored page and prediction populations disagree')
    return {'score': score, 'inputs': inputs, 'metrics': metric, 'statuses': statuses,
            'report_sha256': sha_file(report_path), 'input_sha256': sha_file(inputs_path)}


def official_cluster(name):
    # Preserve the established ODB document heuristic from
    # /data/analysis/exp1013-ablation/tools/compare.py:doc_cluster.
    match = re.match(r'(.+?)(_extracted_page_\d+|_page_\d+|\.pdf_\d+)\.(png|jpg|jpeg)$', name)
    if match:
        return match.group(1) + match.group(2).split('_')[0][:5]
    match = re.match(r'^((?:notes|newspaper)_[0-9a-f]{32})_\d+\.(jpg|png)$', name)
    if match:
        return match.group(1)
    match = re.match(r'^(book_(?:en|zh)_.+)_\d+\.(png|jpg)$', name)
    return match.group(1) if match else 'single:' + name


def clusters_for(pages, dataset, real_manifest=None):
    if dataset == 'official':
        mapping = {page: official_cluster(page) for page in pages}
        return mapping, {'method': 'established_odb_document_filename_heuristic',
                         'singleton_fallback_pages': sum(v.startswith('single:') for v in mapping.values())}
    if dataset == 'synthetic':
        return {page: page for page in pages}, {
            'method': 'paired_page_resampling',
            'limitation': 'Conditional on the fixed synthetic corpus; shared templates/content-pool dependence is not modeled.'}
    if dataset != 'real':
        raise ValueError('unknown evaluation dataset')
    if real_manifest is None:
        raise ValueError('real multilingual comparisons require the original document manifest')
    rows = [json.loads(line) for line in real_manifest.read_text().splitlines() if line.strip()]
    by_page, hashes_by_document = {}, collections.defaultdict(set)
    for row in rows:
        key, digest, document = row.get('page_id'), row.get('pdf_sha256'), row.get('doc_id')
        if (not isinstance(key, str) or not key.strip() or key in by_page or
                not (digest or document) or
                any(value is not None and (not isinstance(value, str) or not value.strip())
                    for value in (digest, document))):
            raise ValueError('real document manifest has missing or duplicate identities')
        if digest and document:
            hashes_by_document[document].add(digest)
        by_page[key] = (digest, document)
    if any(len(values) > 1 for values in hashes_by_document.values()):
        raise ValueError('real document identity maps to conflicting PDF hashes')
    # Resolve aliases over the complete manifest before assigning clusters: a
    # page without a hash must stay with hashed pages from the same document.
    canonical = {}
    resolved_aliases = 0
    for key, (digest, document) in by_page.items():
        if not digest and hashes_by_document.get(document):
            digest = next(iter(hashes_by_document[document]))
            resolved_aliases += 1
        canonical[key] = 'pdf:' + digest if digest else 'doc:' + document
    mapped, selected = {}, set()
    for page in pages:
        keys = {page} & by_page.keys()
        if Path(page).suffix.lower() in {'.png', '.jpg', '.jpeg', '.webp', '.tif', '.tiff'}:
            keys |= {Path(page).stem} & by_page.keys()
        if len(keys) != 1:
            raise ValueError('evaluation page missing or ambiguous in real document manifest')
        key = next(iter(keys))
        if key in selected:
            raise ValueError('different evaluation pages resolve to the same manifest page')
        selected.add(key)
        mapped[page] = canonical[key]
    return mapped, {
        'method': 'source_pdf_sha256_with_document_alias_resolution',
        'manifest_sha256': sha_file(real_manifest), 'resolved_hashless_pages_in_manifest': resolved_aliases}


def paired_analysis(reference, candidate, reference_status, candidate_status, clusters, draws=10000, seed=42):
    pages = set(reference_status)
    if pages != set(candidate_status) or set(clusters) != pages:
        raise ValueError('comparison must include exactly the same prediction pages')
    differences = {}
    for part in PARTS:
        if not reference[part] or set(reference[part]) != set(candidate[part]) or not set(reference[part]) <= pages:
            raise ValueError('metric page denominators differ: ' + part)
        differences[part] = {p: SIGNS[part] * (candidate[part][p] - value)
                             for p, value in reference[part].items()}
    contributions = {p: statistics.mean(differences[p].values()) * 100 / 3 for p in PARTS}
    delta = sum(contributions.values())

    def subset(selected):
        values = {part: [v for p, v in differences[part].items() if p in selected] for part in PARTS}
        means = {part: statistics.mean(v) if v else None for part, v in values.items()}
        return {'pages': len(selected), 'metric_pages': {part: len(v) for part, v in values.items()},
                'overall_delta': sum(means.values()) * 100 / 3 if all(v is not None for v in means.values()) else None,
                'contribution_to_full_delta': sum(sum(v) / len(differences[part]) * 100 / 3
                                                  for part, v in values.items())}

    strata = {}
    for ref_truncated in (False, True):
        for cand_truncated in (False, True):
            selected = {p for p in pages if (reference_status[p] == 'truncated') == ref_truncated
                        and (candidate_status[p] == 'truncated') == cand_truncated}
            name = f'reference_truncated_{ref_truncated}_candidate_truncated_{cand_truncated}'
            strata[name] = subset(selected)
    if not math.isclose(sum(v['contribution_to_full_delta'] for v in strata.values()), delta, abs_tol=1e-9):
        raise ValueError('truncation strata do not reconstruct the full delta')
    normal = subset({p for p in pages if reference_status[p] == candidate_status[p] == 'ok'})
    cluster_ids = {value: index for index, value in enumerate(sorted(set(clusters.values())))}
    n = len(cluster_ids)
    sums, counts = np.zeros((n, 3)), np.zeros((n, 3))
    for column, part in enumerate(PARTS):
        for page, difference in differences[part].items():
            index = cluster_ids[clusters[page]]
            sums[index, column] += difference
            counts[index, column] += 1
    if draws < 100 or n < 2:
        raise ValueError('at least two clusters and 100 bootstrap draws are required')
    rng = np.random.default_rng(seed)
    samples, invalid = [], 0
    for start in range(0, draws, 256):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(256, draws - start))
        denominator = weights @ counts
        valid = (denominator > 0).all(axis=1)
        invalid += int((~valid).sum())
        samples.extend(((weights[valid] @ sums / denominator[valid]).sum(axis=1) * 100 / 3).tolist())
    interval = np.quantile(samples, [0.025, 0.975]).tolist() if len(samples) >= draws * .95 else None
    return {'overall_delta': delta, 'component_contributions': contributions,
            'reference_status_counts': dict(collections.Counter(reference_status.values())),
            'candidate_status_counts': dict(collections.Counter(candidate_status.values())),
            'both_finished_nonempty': normal, 'truncation_strata': strata,
            'bootstrap': {'draws': draws, 'seed': seed, 'clusters': n, 'valid_draws': len(samples),
                          'draws_missing_a_component': invalid, 'ci95': interval,
                          'interval_condition': 'All three component denominators are nonzero in the resample.',
                          'scope': 'Paired evaluation-sampling uncertainty only; one training seed and one inference per checkpoint.'}}


def main():
    parser = argparse.ArgumentParser()
    for side in ('reference', 'candidate'):
        parser.add_argument('--' + side, type=Path, required=True)
        parser.add_argument('--' + side + '-inputs', type=Path, required=True)
        parser.add_argument('--' + side + '-stage', choices=('one_stage', 'two_stage'), required=True)
    parser.add_argument('--dataset', choices=('official', 'synthetic', 'real'), required=True)
    parser.add_argument('--real-manifest', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not os.path.ismount('/mnt/wangbin02-jfs'):
        raise ValueError('run paired analysis on a CPU worker with JFS')
    reference = load_side(args.reference, args.reference_inputs, args.reference_stage)
    candidate = load_side(args.candidate, args.candidate_inputs, args.candidate_stage)
    kind = compatible(reference['score'], candidate['score'], reference['inputs'], candidate['inputs'])
    if any(side['inputs']['dataset'] != args.dataset for side in (reference, candidate)):
        raise ValueError('selected clustering rule belongs to a different dataset')
    clusters, cluster_info = clusters_for(reference['statuses'], args.dataset, args.real_manifest)
    result = paired_analysis(reference['metrics'], candidate['metrics'], reference['statuses'],
                             candidate['statuses'], clusters)
    expected = candidate['score']['overall'] - reference['score']['overall']
    if not math.isclose(result['overall_delta'], expected, abs_tol=1e-9):
        raise ValueError('paired delta disagrees with the verified overall scores')
    result.update(status='comparison_verified', dataset=args.dataset, comparison_kind=kind,
                  reference={'report_sha256': reference['report_sha256'], 'stage': args.reference_stage,
                             'overall': reference['score']['overall'], 'subject': reference['score']['subject']},
                  candidate={'report_sha256': candidate['report_sha256'], 'stage': args.candidate_stage,
                             'overall': candidate['score']['overall'], 'subject': candidate['score']['subject']},
                  clustering=cluster_info, code_sha256=sha_file(__file__))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps({'dataset': args.dataset, 'delta': result['overall_delta'], 'ci95': result['bootstrap']['ci95']}))


if __name__ == '__main__':
    main()
