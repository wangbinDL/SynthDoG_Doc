"""Freeze three evaluation populations and image fingerprints on a JFS worker."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def population_rows(dataset, sources):
    """Names are scorer identities; aliases are collision-free inference keys."""
    ground_truth, rows, names, stems = [], [], set(), set()
    for source in sources:
        pages = json.loads(Path(source['gt']).read_text())
        if len(pages) != source['pages']:
            raise ValueError(f"source page count changed: {source['gt']}")
        for page in pages:
            name = Path(page['page_info']['image_path']).name
            stem = Path(name).stem
            if not name or name in names or stem in stems:
                raise ValueError(f'duplicate scorer identity: {dataset}/{name}')
            names.add(name)
            stems.add(stem)
            candidates = []
            for root in [source['images'], *source.get('fallback_images', [])]:
                candidates.append(Path(root) / name)
                if '__' in name:
                    candidates.append(Path(root) / name.split('__')[1] / name)
            image = next((p.resolve() for p in candidates if p.is_file()), None)
            if image is None:
                raise ValueError(f'missing evaluation image: {name}; checked {candidates}')
            original = str(image)
            if source.get('delivery_images'):
                delivery = Path(source['delivery_images']) / name
                delivery.parent.mkdir(parents=True, exist_ok=True)
                if delivery.exists():
                    if sha_file(delivery) != sha_file(image):
                        raise ValueError(f'delivery image differs from source: {delivery}')
                else:
                    temp = delivery.with_suffix(delivery.suffix + '.tmp')
                    shutil.copyfile(image, temp)
                    temp.replace(delivery)
                image = delivery.resolve()
            rows.append({'dataset': dataset, 'name': name, 'page_id': stem,
                         'record_id': f'{dataset}-{len(rows):05d}{Path(name).suffix}',
                         'image': str(image), 'source_image': original, 'source': source['name']})
            ground_truth.append(page)
    return ground_truth, rows


def image_fingerprint(row):
    return {**row, 'image_sha256': sha_file(row['image']),
            'image_bytes': Path(row['image']).stat().st_size}


def make_canary(folder, report, rows, per_dataset=8, final_folder=None):
    out = folder / 'canary'
    logical_out = (final_folder or folder) / 'canary'
    (out / 'gt').mkdir(parents=True)
    result = copy.deepcopy(report)
    result.update(diagnostic=True, parent_contract_sha256=sha_file(folder / 'MANIFEST.json'))
    selected = []
    for dataset in result['datasets']:
        candidates = [row for row in rows if row['dataset'] == dataset]
        subset = [candidates[i * len(candidates) // per_dataset] for i in range(per_dataset)]
        names = {row['name'] for row in subset}
        gt = json.loads((folder / 'gt' / f'{dataset}.json').read_text())
        target = out / 'gt' / f'{dataset}.json'
        target.write_text(json.dumps([p for p in gt if Path(p['page_info']['image_path']).name in names],
                                     ensure_ascii=False))
        result['datasets'][dataset].update(
            pages=len(subset), gt=str(logical_out / 'gt' / f'{dataset}.json'), gt_sha256=sha_file(target),
            dataset_sha256=canonical_sha([{'name': r['name'], 'image_sha256': r['image_sha256']}
                                          for r in subset]))
        selected.extend(subset)
    population = out / 'pages.jsonl'
    population.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in selected))
    result.update(total_pages=len(selected), population_sha256=sha_file(population))
    (out / 'MANIFEST.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sources', type=Path, required=True)
    ap.add_argument('--prompts', type=Path, required=True)
    ap.add_argument('--runtime', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--report', type=Path, required=True)
    args = ap.parse_args()
    if not os.path.ismount('/mnt/wangbin02-jfs'):
        raise ValueError('JFS is not mounted')
    source_spec = json.loads(args.sources.read_text())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = (args.out.parent / (args.out.name + '.freeze.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.out.exists():
        completed = json.loads((args.out / 'MANIFEST.json').read_text())
        if completed['status'] != 'frozen' or completed['sources_sha256'] != sha_file(args.sources):
            raise ValueError('existing contract has a different identity')
        if sha_file(args.out / 'pages.jsonl') != completed['population_sha256']:
            raise ValueError('existing frozen population changed')
        args.report.write_text(json.dumps(completed, ensure_ascii=False, indent=2))
        print('EXISTING_EVAL_CONTRACT_VERIFIED', flush=True)
        return
    prompts = {row['element']: row['prompt'].removeprefix('<image>')
               for row in json.loads(args.prompts.read_text())['prompts']}
    if set(prompts) != {'markdown', 'layout', 'text', 'formula', 'table'}:
        raise ValueError('incomplete task prompt contract')
    runtime = json.loads((args.runtime / 'CODE.json').read_text())
    for name, expected in runtime['files'].items():
        if sha_file(args.runtime / name) != expected:
            raise ValueError(f'frozen runtime changed: {name}')
    work = Path(tempfile.mkdtemp(prefix=args.out.name + '.building-', dir=args.out.parent))
    (work / 'gt').mkdir()
    generation = {'max_pixels': 4000000, 'max_new_tokens': 16384,
                  'max_model_len': 65536, 'temperature': 0.0,
                  'enable_thinking': False, 'repetition_penalty': 1.1,
                  'presence_penalty': 0.0, 'frequency_penalty': 0.0,
                  'max_images': 1, 'tensor_parallel_size': 1,
                  'max_num_seqs': 32, 'chunk': 64, 'seed': 0,
                  'gpu_memory_utilization': 0.85, 'gdn_prefill_backend': 'triton'}
    crop = {'parser': 'v2-complete-json-prefix-training-and-native-qwen',
            'coordinate_scales': {'bbox': 'normalized_0_1', 'bbox_2d': 'native_qwen_0_1000'},
            'label_mapping': 'frozen_pilot_twostage.LABEL_ALIASES',
            'unlabelled_text_content': 'text_recognition_only_never_reuse_predicted_text',
            'layout_source': 'same_model_prediction', 'record_key': 'index',
            'pad_pixels': 4, 'minimum_side': 8, 'maximum_aspect_ratio': 100,
            'maximum_blocks': None, 'rotation': 'not_applied',
            'container_filter': 'frozen_ts_build.plan_blocks',
            'reading_order': 'stable_sort_order_then_output_index',
            'join': 'two_newlines', 'empty_page': 'preserve_empty_prediction',
            'unknown_block_type': 'skip_and_count', 'invalid_box': 'skip_and_count'}
    settings = {}
    for stage, tasks in [('one_stage', ['markdown']),
                         ('two_stage', ['layout', 'text', 'formula', 'table'])]:
        value = {'stage': stage, 'generation': generation,
                 'prompts': {task: prompts[task] for task in tasks},
                 'runtime_sha256': canonical_sha(runtime),
                 'crop': crop if stage == 'two_stage' else None}
        settings[stage] = {**value, 'setting_id': canonical_sha(value)}
    report = {'status': 'frozen', 'schema_version': 1, 'datasets': {},
              'settings': settings, 'prompts': prompts, 'runtime': runtime,
              'sources_sha256': sha_file(args.sources)}
    all_rows = []
    for dataset, sources in source_spec.items():
        gt, rows = population_rows(dataset, sources)
        target = work / 'gt' / f'{dataset}.json'
        if len(sources) == 1:
            shutil.copyfile(sources[0]['gt'], target)
        else:
            target.write_text(json.dumps(gt, ensure_ascii=False))
        with ThreadPoolExecutor(max_workers=8) as pool:
            rows = list(pool.map(image_fingerprint, rows))
        report['datasets'][dataset] = {
            'pages': len(rows), 'gt': str(args.out / 'gt' / f'{dataset}.json'), 'gt_sha256': sha_file(target),
            'dataset_sha256': canonical_sha([
                {'name': row['name'], 'image_sha256': row['image_sha256']} for row in rows]),
            'sources': [{**s, 'gt_sha256': sha_file(s['gt'])} for s in sources]}
        all_rows.extend(rows)
        print('FROZEN_POPULATION', dataset, len(rows), flush=True)
    population = work / 'pages.jsonl'
    population.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in all_rows))
    report['population_sha256'] = sha_file(population)
    report['total_pages'] = len(all_rows)
    if {k: v['pages'] for k, v in report['datasets'].items()} != {
            'official': 1651, 'synthetic': 1980, 'real': 1883}:
        raise ValueError('pilot evaluation population differs from the agreed matrix')
    (work / 'MANIFEST.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    make_canary(work, report, all_rows, final_folder=args.out)
    work.rename(args.out)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print('EVAL_CONTRACT_FROZEN', report['total_pages'], flush=True)


if __name__ == '__main__':
    main()
