"""Score one frozen dataset and both prediction chains in a CPU worker.

The standard pinned ODB scorer owns calibration and scoring. This wrapper
verifies inference identity, retains every page, and verifies page aggregation.
"""
import argparse
import collections
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from bench_collect import clean, page_of, response_of
from freeze_pilot_eval import canonical_sha, sha_file
from run_pilot_eval import atomic_json, load_jsonl
from verify_benchmark_scores import verify_job

STAGES = ('one_stage', 'two_stage')


def prediction_population(rows, expected):
    identities = [page_of(row) for row in rows]
    if len(identities) != len(set(identities)) or set(identities) != set(expected):
        raise ValueError('inference population is incomplete, unexpected, or duplicated')
    if any(row.get('status') not in {'ok', 'empty', 'truncated'} for row in rows):
        raise ValueError('unexpected status in a completed local inference')
    return dict(zip(identities, rows, strict=True))


def ruler_identity(ruler, cleaner_sha):
    """Exclude model/output locations while retaining scoring implementation."""
    value = {key: ruler[key] for key in ['schema', 'image_digest', 'harness_sha256',
                                       'dataset_sha256', 'scoring_config', 'dataset_manifest']}
    value['scorer_tree_sha256'] = ruler['evidence']['scorer_tree']['sha256']
    value['subset_serializer_sha256'] = ruler['evidence']['dataset_sha256']['derived_from']['serializer_sha256']
    value['prediction_cleaner_sha256'] = cleaner_sha
    return canonical_sha(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contract', type=Path, required=True)
    ap.add_argument('--inference', type=Path, required=True)
    ap.add_argument('--dataset', choices=['official', 'synthetic', 'real'], required=True)
    ap.add_argument('--runtime', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    if not os.path.ismount('/mnt/wangbin02-jfs'):
        raise ValueError('JFS is not mounted')
    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / '.active.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    runtime = json.loads((args.runtime / 'RUNTIME.json').read_text())
    for name, expected in runtime['files'].items():
        if sha_file(args.runtime / name) != expected:
            raise ValueError(f'frozen scoring runtime changed: {name}')
    contract = json.loads((args.contract / 'MANIFEST.json').read_text())
    inference = json.loads((args.inference / 'DONE.json').read_text())
    if contract['status'] != 'frozen' or contract.get('diagnostic'):
        raise ValueError('only a complete, formal evaluation contract can be scored')
    if (inference['status'] != 'inference_complete' or
            inference['contract_sha256'] != sha_file(args.contract / 'MANIFEST.json')):
        raise ValueError('inference does not belong to this frozen contract')
    dataset = contract['datasets'][args.dataset]
    gt = Path(dataset['gt'])
    if sha_file(gt) != dataset['gt_sha256']:
        raise ValueError('scoring ground truth changed')
    names = {Path(page['page_info']['image_path']).name for page in json.loads(gt.read_text())}
    expected_pages = {Path(name).stem for name in names}
    if len(names) != dataset['pages'] or len(expected_pages) != len(names):
        raise ValueError('ground truth page identities collide')
    inputs = {'subject': inference['subject'], 'dataset': args.dataset,
              'contract_sha256': inference['contract_sha256'],
              'inference_done_sha256': sha_file(args.inference / 'DONE.json'),
              'runtime_sha256': sha_file(args.runtime / 'RUNTIME.json'), 'predictions': {}}
    populations = {}
    for stage in STAGES:
        result = inference['results'][stage][args.dataset]
        if result['pages'] != dataset['pages'] or sha_file(result['raw']) != result['sha256']:
            raise ValueError('raw prediction identity changed')
        if result['setting_id'] != contract['settings'][stage]['setting_id']:
            raise ValueError('inference setting differs from frozen contract')
        population = prediction_population(load_jsonl(result['raw']), expected_pages)
        populations[stage] = population
        inputs['predictions'][stage] = result
    identity_path = args.out / 'INPUTS.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != inputs:
        raise ValueError('scoring input identity differs from the previous attempt')
    atomic_json(identity_path, inputs)
    if (args.out / 'VERIFIED.json').exists():
        report = json.loads((args.out / 'VERIFIED.json').read_text())
        if report['inputs_sha256'] != sha_file(identity_path):
            raise ValueError('completed score has different inputs')
        atomic_json(args.report, report)
        print('PILOT_SCORE_ALREADY_VERIFIED', args.dataset, flush=True)
        return
    pred_root = args.out / 'md'
    for stage, population in populations.items():
        folder = pred_root / stage
        folder.mkdir(parents=True, exist_ok=True)
        for name, row in population.items():
            path = folder / (name + '.md')
            content = clean(response_of(row)) + '\n'
            if path.exists() and path.read_text() != content:
                raise ValueError('previous Markdown scoring input changed')
            path.write_text(content)
        if {path.stem for path in folder.glob('*.md')} != expected_pages:
            raise ValueError('scoring Markdown population changed')
    scores = {}
    for stage in STAGES:
        stage_root = args.out / stage
        stage_root.mkdir(exist_ok=True)
        completed = stage_root / 'VERIFIED.json'
        if completed.exists():
            score = json.loads(completed.read_text())
            if score['inputs_sha256'] != sha_file(identity_path):
                raise ValueError('completed stage has different inputs')
            scores[stage] = score
            continue
        attempt = stage_root / f'attempt-{time.time_ns()}'
        attempt.mkdir()
        spec = dict(runtime['spec_template'], benchmark_id='sdd-pilot-' + args.dataset,
                    name=stage, pred_dir=str(pred_root / stage), gt_source=str(gt),
                    gt_source_sha256=dataset['gt_sha256'], expected_pages=dataset['pages'],
                    out_dir=str(attempt / 'out'), copy_dir=str(attempt / 'copy'),
                    subject={'ckpt_ref': inference['subject']['model'],
                             'ckpt_sha256': inference['subject']['sha256'],
                             'inference_done_sha256': inputs['inference_done_sha256']})
        spec_path = attempt / 'spec.json'
        atomic_json(spec_path, spec)
        atomic_json(args.out / 'progress.json', {'stage':stage,'attempt':str(attempt),'time':time.time()})
        subprocess.run([sys.executable, '-u', str(args.runtime / 'odb_pinned_score.py'),
                        str(spec_path)], check=True)
        summary_path = attempt / 'out/summary.json'
        summary = json.loads(summary_path.read_text())
        if not summary['all_ok'] or len(summary['jobs']) != 1:
            raise ValueError('pinned scoring job did not finish')
        ruler = summary['_meta']['ruler']
        if not ruler['evidence']['calibration']['pass']:
            raise ValueError('scorer calibration did not pass')
        if ruler['harness_sha256'] != runtime['spec_template']['worker_sha256']:
            raise ValueError('scorer wrapper changed')
        measured = verify_job(attempt / 'out', summary['jobs'][0], names, pred_root,
                              args.out / 'page_metrics')
        score = {**measured, 'status':'verified', 'stage':stage,
                 'dataset_sha256':dataset['dataset_sha256'],'gt_sha256':dataset['gt_sha256'],
                 'setting_id':contract['settings'][stage]['setting_id'],
                 'ruler_id':ruler_identity(ruler, runtime['files']['bench_collect.py']),
                 'ruler':ruler,'subject':inference['subject'],
                 'reading_order_edit':summary['jobs'][0]['reading_order_edit'],
                 'prediction_status_counts':dict(collections.Counter(
                     row['status'] for row in populations[stage].values())),
                 'prediction_sha256':inputs['predictions'][stage]['sha256'],
                 'summary_sha256':sha_file(summary_path), 'inputs_sha256':sha_file(identity_path)}
        atomic_json(completed, score)
        scores[stage] = score
    if scores['one_stage']['ruler_id'] != scores['two_stage']['ruler_id']:
        raise ValueError('scoring rules differ between prediction chains')
    report = {'status':'verified','dataset':args.dataset,'label':inference['label'],
              'inputs_sha256':sha_file(identity_path),'results':scores}
    atomic_json(args.out / 'VERIFIED.json', report)
    atomic_json(args.report, report)
    print('PILOT_DATASET_SCORED', args.dataset, {k:v['overall'] for k,v in scores.items()}, flush=True)


if __name__ == '__main__':
    main()
