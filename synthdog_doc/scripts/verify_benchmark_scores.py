"""Recompute page-averaged OCR scores and check the complete prediction set."""
import argparse
import collections
import json
import math
import re
import statistics
from pathlib import Path

from freeze_pilot_eval import sha_file


def per_page(samples, field=None):
    grouped = collections.defaultdict(list)
    for identity, value in samples.items():
        match = re.fullmatch(r'(.*)_\[[^\]]*\]', identity)
        if match is None:
            raise ValueError(f'unknown element-to-page identity: {identity}')
        score = value[field] if field else value
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError('invalid element score')
        grouped[match[1]].append(score)
    return {name: statistics.mean(values) for name, values in grouped.items()}


def verify_job(run, job, gt_names, pred_root, evidence):
    name = job['name']
    if job['returncode'] != 0 or job['missing_metrics']:
        raise ValueError(f'unfinished scorer: {name}')
    if job['page_count'] != len(gt_names) or job['pred_files'] != len(gt_names):
        raise ValueError(f'incomplete scorer population: {name}')
    predictions = {p.stem for p in (pred_root / name).glob('*.md')}
    if predictions != {Path(page).stem for page in gt_names}:
        raise ValueError(f'markdown population mismatch: {name}')
    folder = run / 'result' / name
    prefix = name + '_quick_match_'
    paths = {key: folder / (prefix + suffix + '.json') for key, suffix in {
        'text_edit': 'text_block_per_page_edit',
        'formula_cdm': 'display_formula_per_sample_CDM',
        'table_teds': 'table_per_table_TEDS'}.items()}
    metric = {key: json.loads(path.read_text()) for key, path in paths.items()}
    metric['formula_cdm'] = per_page(metric['formula_cdm'])
    metric['table_teds'] = per_page(metric['table_teds'], 'TEDS')
    measured = {}
    for key, pages in metric.items():
        if not pages or not set(pages) <= gt_names:
            raise ValueError(f'unknown or empty metric population: {name}/{key}')
        if not all(type(v) in (int, float) and math.isfinite(v) for v in pages.values()):
            raise ValueError(f'invalid page score: {name}/{key}')
        measured[key] = statistics.mean(pages.values())
        if not math.isclose(measured[key], job[key], abs_tol=1e-9):
            raise ValueError(f'page aggregation disagrees with summary: {name}/{key}: '
                             f'{measured[key]} != {job[key]}')
    measured['overall'] = (1 - measured['text_edit'] + measured['formula_cdm'] + measured['table_teds']) / 3 * 100
    if not math.isclose(measured['overall'], job['overall'], abs_tol=1e-9):
        raise ValueError(f'overall disagrees with components: {name}')
    evidence.mkdir(parents=True, exist_ok=True)
    page_output = evidence / f'{name}.per_page.json'
    page_output.write_text(json.dumps(metric, ensure_ascii=False))
    run_summary = json.loads((folder / (prefix + 'run_summary.json')).read_text())
    return {'status': 'score_verified', 'name': name, 'pages': len(gt_names), **measured,
            'healthy': job['healthy'], 'match_fallbacks': job['match_fallbacks'],
            'degraded_cases': job['degraded_cases'],
            'metric_page_counts': {key: len(value) for key, value in metric.items()},
            'score_run': str(run), 'page_metrics': str(page_output),
            'page_metrics_sha256': sha_file(page_output),
            'source_metric_sha256': {key: sha_file(path) for key, path in paths.items()},
            'run_summary_sha256': sha_file(folder / (prefix + 'run_summary.json')),
            'stage_execution': run_summary.get('stage_execution', {}),
            'page_denominators': run_summary.get('page_denominators', {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--gt', type=Path, required=True)
    ap.add_argument('--pred-root', type=Path, required=True)
    ap.add_argument('--evidence', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    gt = json.loads(args.gt.read_text())
    names = {Path(page['page_info']['image_path']).name for page in gt}
    if len(names) != len(gt) or len({Path(name).stem for name in names}) != len(names):
        raise ValueError('ground truth page identities collide')
    summary = json.loads((args.run / 'summary.json').read_text())
    results = [verify_job(args.run, job, names, args.pred_root, args.evidence)
               for job in summary['jobs']]
    report = {'status': 'verified', 'gt_sha256': sha_file(args.gt),
              'summary_sha256': sha_file(args.run / 'summary.json'), 'models': results}
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
