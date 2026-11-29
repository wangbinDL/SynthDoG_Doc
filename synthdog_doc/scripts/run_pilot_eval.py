"""Run one model's six evaluations in an isolated, whole-node GPU job.

Ground truth is used only to define the frozen page population. The second
stage consumes model-predicted boxes, including empty and truncated layouts.
"""
import argparse
import collections
import concurrent.futures
import fcntl
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from freeze_pilot_eval import canonical_sha, sha_file


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def assert_coverage(rows, expected):
    ids = [row['record_id'] for row in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError(f'prediction population mismatch: {len(ids)}/{len(expected)}')


def observed_setting_matches(key, observed, expected):
    if key == 'enable_thinking':
        return str(observed).lower() == str(expected).lower()
    return observed == expected


def write_frozen_jsonl(path, rows):
    content = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f'frozen input changed: {path}')
    else:
        path.write_text(content)


def model_identity(model):
    index = model / 'model.safetensors.index.json'
    if index.exists():
        weights = sorted(set(json.loads(index.read_text())['weight_map'].values()))
    else:
        weights = ['model.safetensors']
    names = weights + ['config.json', 'tokenizer_config.json', 'tokenizer.json']
    names += [name for name in ['chat_template.jinja', 'chat_template.json',
                               'preprocessor_config.json', 'generation_config.json']
              if (model / name).exists()]
    hashes = {name: sha_file(model / name) for name in names}
    return {'model': str(model), 'files': hashes, 'sha256': canonical_sha(hashes)}


def prediction_row(page, raw, truncated):
    response = raw.get('response') or ''
    status = 'truncated' if truncated else ('ok' if response.strip() else 'empty')
    return {**raw, 'record_id': page['name'], 'image_id': page['page_id'],
            'pred_markdown': response, 'status': status,
            'source_record_id': page['record_id']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--contract', type=Path, required=True)
    ap.add_argument('--runtime', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--logs', type=Path, required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--gpus', type=int, default=8)
    ap.add_argument('--resume', action='store_true')
    args = ap.parse_args()
    if not os.path.ismount('/mnt/wangbin02-jfs') or args.gpus != 8:
        raise ValueError('pilot evaluation requires a JFS mount and one whole eight-GPU node')
    args.logs.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = (args.out.parent / (args.out.name + '.active.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((args.contract / 'MANIFEST.json').read_text())
    if manifest['status'] != 'frozen':
        raise ValueError('evaluation contract is not frozen')
    if sha_file(args.contract / 'pages.jsonl') != manifest['population_sha256']:
        raise ValueError('evaluation page population changed')
    for dataset in manifest['datasets'].values():
        if sha_file(dataset['gt']) != dataset['gt_sha256']:
            raise ValueError('frozen evaluation ground truth changed')
    for name, expected in manifest['runtime']['files'].items():
        if sha_file(args.runtime / name) != expected:
            raise ValueError(f'frozen runtime changed: {name}')
    pages = load_jsonl(args.contract / 'pages.jsonl')
    assert_coverage(pages, [row['record_id'] for row in pages])
    if len(pages) != manifest['total_pages']:
        raise ValueError('evaluation page count changed')
    generation = manifest['settings']['one_stage']['generation']
    if generation != manifest['settings']['two_stage']['generation']:
        raise ValueError('generation differs between prediction chains')
    gpu_names = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True).splitlines()
    if len(gpu_names) != args.gpus or len(set(gpu_names)) != 1:
        raise ValueError(f'expected eight identical GPUs: {gpu_names}')
    subject = model_identity(args.model)
    spec = {'label': args.label, 'subject': subject,
            'contract_sha256': sha_file(args.contract / 'MANIFEST.json'), 'gpus': gpu_names}
    args.out.mkdir(parents=True, exist_ok=args.resume)
    if (args.out / 'RUN.json').exists():
        if json.loads((args.out / 'RUN.json').read_text()) != spec:
            raise ValueError('resume identity differs from the original inference job')
    else:
        atomic_json(args.out / 'RUN.json', spec)
    if (args.out / 'DONE.json').exists():
        done = json.loads((args.out / 'DONE.json').read_text())
        if done.get('status') != 'inference_complete' or done.get('subject') != subject:
            raise ValueError('invalid completion evidence')
        raise ValueError('this evaluation is already complete; do not resubmit it')
    progress, state_lock = {}, threading.Lock()

    def update(slot, stage, **extra):
        with state_lock:
            progress[str(slot)] = {'stage': stage, 'time': time.time(), **extra}
            p = args.logs / 'progress.tmp'
            p.write_text(json.dumps({'label': args.label, 'time': time.time(),
                                     'shards': progress}, indent=2))
            p.replace(args.logs / 'progress.json')

    def command(slot, stage, argv, environment, allowed=(0,)):
        update(slot, stage, command=argv)
        with (args.logs / f'shard{slot}.{stage}.log').open('a') as log:
            result = subprocess.run(argv, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode not in allowed:
            raise RuntimeError(f'shard {slot} {stage} failed: {result.returncode}')
        return result.returncode

    def shard(slot):
        selected = pages[slot::args.gpus]
        work = args.out / f'shard{slot}'
        work.mkdir(exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(slot), PYTHONPATH=str(args.runtime),
                   TS_RECORD_KEY='index', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   MODELSCOPE_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2')
        with tempfile.TemporaryDirectory(prefix=f'sdd-eval-{slot}-', dir='/dev/shm') as temporary:
            temp = Path(temporary)
            images = temp / 'images'
            images.mkdir()
            env.update(VLLM_CACHE_ROOT=str(temp / 'vllm'), TRITON_CACHE_DIR=str(temp / 'triton'))
            for page in selected:
                if sha_file(page['image']) != page['image_sha256']:
                    raise ValueError(f"evaluation image changed: {page['image']}")
                (images / page['record_id']).symlink_to(page['image'])

            def infer(stage, inputs, output):
                if not inputs:
                    if output.exists() and output.stat().st_size:
                        raise ValueError(f'stale output for an empty crop population: {output}')
                    output.touch(exist_ok=True)
                    return []
                inp = work / f'{stage}.input.jsonl'
                write_frozen_jsonl(inp, inputs)
                if output.exists():
                    already = load_jsonl(output)
                    ids = [row['record_id'] for row in already]
                    if len(ids) != len(set(ids)) or not set(ids) <= {r['record_id'] for r in inputs}:
                        raise ValueError(f'unsafe inference resume population: {output}')
                cmd = ['python3', '-u', '-m', 'docparse.evaluate.vllm_infer',
                       '--model', str(args.model), '--in', str(inp), '--out', str(output),
                       '--enable-thinking', 'false', '--prompt-style', 'chat']
                for key in ['max_pixels', 'max_new_tokens', 'max_model_len', 'max_num_seqs',
                            'chunk', 'repetition_penalty', 'presence_penalty', 'frequency_penalty',
                            'max_images', 'tensor_parallel_size', 'gpu_memory_utilization',
                            'gdn_prefill_backend']:
                    cmd.extend(['--' + key.replace('_', '-'), str(generation[key])])
                cmd.extend(['--temperature', str(generation['temperature']), '--seed', str(generation['seed'])])
                if not output.exists() or len(load_jsonl(output)) != len(inputs):
                    # Frozen vLLM also filters completed record IDs on partial resumes.
                    command(slot, stage, cmd, env)
                result = load_jsonl(output)
                assert_coverage(result, [row['record_id'] for row in inputs])
                if any(row['prompt_style'] != 'chat+nothink' for row in result):
                    raise ValueError('thinking-disabled chat wrapping was not observed')
                meta = work / f'infer_meta.{output.stem}.json'
                observed = json.loads(meta.read_text())['generation']
                for key in generation:
                    if not observed_setting_matches(key, observed[key], generation[key]):
                        raise ValueError(f'unexpected observed inference setting: {key}')
                return result

            def inputs(task):
                return [{'record_id': page['record_id'], 'images': [page['image']],
                         'messages': [{'role': 'user', 'content': '<image>' + manifest['prompts'][task]}]}
                        for page in selected]

            direct = infer('direct', inputs('markdown'), work / 'direct.jsonl')
            layout = infer('layout', inputs('layout'), work / 'layout.jsonl')
            crops_path = work / 'crops.input.jsonl'
            crop_args = ['python3', '-u', str(args.runtime / 'pilot_twostage.py'), 'crops',
                         '--layout', str(work / 'layout.jsonl'), '--images', str(images),
                         '--crops', str(temp / 'crops'), '--out', str(crops_path),
                         '--stats', str(work / 'crops.stats.json'), '--pad', '4']
            for task in ['text', 'formula', 'table']:
                crop_args.extend(['--ins-' + task, manifest['prompts'][task]])
            crop_rc = command(slot, 'crops', crop_args, env, allowed=(0, 1))
            crops = load_jsonl(crops_path)
            crop_stats = json.loads((work / 'crops.stats.json').read_text())
            if crop_stats.get('pages') != len(selected) or bool(crops) != (crop_rc == 0):
                raise ValueError('crop preparation failed or lost layout pages')
            # Crop paths live in this process's tmpfs. Preserve their actual mapping
            # as evidence, but write the stage input anew on a reconciled resume.
            if args.resume and (work / 'recognize.input.jsonl').exists():
                previous = load_jsonl(work / 'recognize.input.jsonl')
                for old, new in zip(previous, crops, strict=True):
                    if {k: v for k, v in old.items() if k != 'images'} != {
                            k: v for k, v in new.items() if k != 'images'}:
                        raise ValueError('crop plan changed during resume')
                (work / 'recognize.input.jsonl').rename(work / f'recognize.input.previous-{time.time_ns()}.jsonl')
            recognized = infer('recognize', crops, work / 'recognized.jsonl')
            command(slot, 'assemble', ['python3', '-u', str(args.runtime / 'pilot_twostage.py'),
                    'assemble', '--layout', str(work / 'layout.jsonl'), '--recognized',
                    str(work / 'recognized.jsonl'), '--out', str(work / 'assembled.jsonl'),
                    '--stats', str(work / 'assemble.stats.json')], env)
            assembled = load_jsonl(work / 'assembled.jsonl')
            assert_coverage(assembled, [row['record_id'] for row in selected])
            direct_map = {row['record_id']: row for row in direct}
            layout_map = {row['record_id']: row for row in layout}
            assembled_map = {row['record_id']: row for row in assembled}
            crop_truncated = collections.Counter()
            crop_tokens = collections.Counter()
            for row in recognized:
                parent = row['record_id'].rsplit('#', 2)[0]
                crop_truncated[parent] += int(row['finish_reason'] == 'length')
                crop_tokens[parent] += row['n_tokens']
            outputs = {'one_stage': [], 'two_stage': []}
            for page in selected:
                rid = page['record_id']
                one = prediction_row(page, direct_map[rid], direct_map[rid]['finish_reason'] == 'length')
                raw = {**assembled_map[rid], 'layout_finish_reason': layout_map[rid]['finish_reason'],
                       'layout_tokens': layout_map[rid]['n_tokens'], 'crop_tokens': crop_tokens[rid],
                       'truncated_crops': crop_truncated[rid]}
                two = prediction_row(page, raw, raw['layout_finish_reason'] == 'length' or crop_truncated[rid] > 0)
                outputs['one_stage'].append((page['dataset'], one))
                outputs['two_stage'].append((page['dataset'], two))
            update(slot, 'complete', pages=len(selected), crops=len(crops))
            return outputs

    combined = {stage: collections.defaultdict(list) for stage in ['one_stage', 'two_stage']}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.gpus) as pool:
        futures = [pool.submit(shard, slot) for slot in range(args.gpus)]
        for future in concurrent.futures.as_completed(futures):
            for stage, rows in future.result().items():
                for dataset, row in rows:
                    combined[stage][dataset].append(row)
    report = {'status': 'inference_complete', 'label': args.label,
              'contract_sha256': spec['contract_sha256'], 'subject': subject, 'results': {}}
    for stage, datasets in combined.items():
        report['results'][stage] = {}
        for dataset, rows in datasets.items():
            expected = [page['name'] for page in pages if page['dataset'] == dataset]
            assert_coverage(rows, expected)
            folder = args.out / dataset
            folder.mkdir(exist_ok=True)
            output = folder / f'{stage}.jsonl'
            output.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n'
                                      for row in sorted(rows, key=lambda row: row['record_id'])))
            report['results'][stage][dataset] = {
                'pages': len(rows), 'status_counts': dict(collections.Counter(row['status'] for row in rows)),
                'raw': str(output), 'sha256': sha_file(output),
                'setting_id': manifest['settings'][stage]['setting_id']}
    atomic_json(args.out / 'DONE.json', report)
    atomic_json(args.logs / 'DONE.json', report)
    print('PILOT_INFERENCE_COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
