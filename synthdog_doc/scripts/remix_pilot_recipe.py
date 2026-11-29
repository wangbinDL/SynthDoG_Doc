"""Reorder existing frozen occurrences without changing selection or training.

Each source fragment is fully permuted first. A remaining-count merge then
gives a uniform permutation within each already balanced bucket. This breaks
source-local task runs, which a small row window alone cannot remove.
"""
import argparse
import collections
import copy
import hashlib
import json
import multiprocessing
import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from freeze_pilot_recipes import (
    ARMS, BUCKETS, TRAIN_SCHEMA, atomic_json, finish_bucket,
)
from prepare_pilot_synthetic import file_sha


def permutation_seed(parent_sha, relative_path, seed):
    payload = json.dumps(['full_fragment_permutation_v1', parent_sha, relative_path, seed],
                         separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], 'big')


def shuffle_fragment(spec):
    source, output, item, parent_sha, seed, max_bytes = spec
    pa.set_cpu_count(1)
    src, dest = Path(source) / item['path'], Path(output) / item['path']
    receipt = dest.with_suffix('.permutation.json')
    identity = {'parent_sha256': parent_sha, 'input_sha256': item['sha256'],
                'path': item['path'], 'seed': seed, 'rows': item['rows']}
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous['identity'] != identity or file_sha(dest) != previous['output']['sha256']:
            raise ValueError('existing shuffled fragment changed or has a different identity')
        return previous['output']
    if dest.exists():
        raise ValueError('uncommitted shuffled fragment exists; inspect before retry')
    if file_sha(src) != item['sha256']:
        raise ValueError('source fragment no longer matches the frozen producer')
    parquet = pq.ParquetFile(src)
    unpacked_bytes = sum(parquet.metadata.row_group(i).total_byte_size
                         for i in range(parquet.num_row_groups))
    # This limits uncompressed Parquet encoding bytes, not Python-object RSS.
    # The real worker's memory use and process count need separate monitoring.
    if unpacked_bytes > max_bytes:
        raise ValueError(f'fragment exceeds Parquet metadata byte limit: {unpacked_bytes} > {max_bytes}')
    rows = []
    for batch in parquet.iter_batches(batch_size=32):
        rows.extend(batch.to_pylist())
    if len(rows) != item['rows'] or len({row['occurrence_id'] for row in rows}) != len(rows):
        raise ValueError('fragment has missing or duplicate occurrences')
    before_tasks = collections.Counter(row['element'] for row in rows)
    random.Random(permutation_seed(parent_sha, item['path'], seed)).shuffle(rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix('.parquet.tmp')
    with pq.ParquetWriter(temporary, TRAIN_SCHEMA, compression='zstd') as writer:
        for start in range(0, len(rows), 32):
            writer.write_table(pa.Table.from_pylist(rows[start:start+32], schema=TRAIN_SCHEMA), row_group_size=8)
    # Full readback here verifies every image/message attachment as well as the
    # occurrence order; counts alone would miss a row/payload mismatch.
    offset = 0
    for batch in pq.ParquetFile(temporary).iter_batches(batch_size=32):
        observed = batch.to_pylist()
        if observed != rows[offset:offset+len(observed)]:
            raise ValueError('shuffled image/message payload or occurrence order changed on readback')
        offset += len(observed)
    if offset != len(rows):
        raise ValueError('shuffled fragment readback ended early')
    temporary.replace(dest)
    result = dict(item, sha256=file_sha(dest), bytes=dest.stat().st_size)
    atomic_json(receipt, {'identity': identity, 'output': result,
                          'task_counts': dict(before_tasks),
                          'uncompressed_bytes': unpacked_bytes, 'all_payloads_read_back_equal': True})
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', choices=ARMS, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--merge-workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-fragment-gib', type=float, default=8)
    parser.add_argument('--canary-only', action='store_true')
    args = parser.parse_args()
    if not os.path.ismount('/mnt/wangbin02-jfs'):
        raise ValueError('JFS must be mounted')
    source, output = args.source.resolve(), args.out.resolve()
    if output == source or source in output.parents or (output / 'MANIFEST.json').exists():
        raise ValueError('use a separate unpublished output version')
    parent_sha = file_sha(source / 'MANIFEST.json')
    manifest = json.loads((source / 'MANIFEST.json').read_text())
    verified = json.loads(args.verification.read_text())
    if (manifest['status'] != 'frozen' or verified['status'] != 'recipe_files_verified' or
            verified['recipe_manifest_sha256'] != parent_sha or
            file_sha(source / 'PLAN.sqlite') != manifest['database_sha256']):
        raise ValueError('parent selection and file acceptance do not agree')
    selected_arms = {ARMS.index(name) for name in args.arms}
    balance = {}
    for arm in args.arms:
        buckets = verified['arms'][arm]['buckets']
        counts = collections.Counter()
        for bucket in buckets:
            counts.update(bucket['task_counts'])
        total = sum(counts.values())
        deviation = max(abs(bucket['task_counts'].get(task, 0)/bucket['rows'] - number/total)*100
                        for bucket in buckets for task, number in counts.items())
        if len(buckets) != BUCKETS or deviation > 0.5:
            raise ValueError('existing bucket populations are not sufficiently balanced')
        balance[arm] = deviation
    output.mkdir(parents=True, exist_ok=True)
    spec = {'algorithm': 'full_fragment_permutation_then_remaining_count_merge_v1',
            'source': str(source), 'source_manifest_sha256': parent_sha,
            'source_verification_sha256': file_sha(args.verification),
            'code_sha256': file_sha(__file__), 'arms': sorted(args.arms), 'seed': args.seed,
            'max_fragment_bytes': int(args.max_fragment_gib * 1024**3),
            'parent_bucket_max_deviation_pp': balance}
    spec_path = output / 'ORDERING_SPEC.json'
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise ValueError('reordering identity changed while resuming')
    atomic_json(spec_path, spec)
    for name in ('PLAN.sqlite', 'PLAN.json', 'BUILD_SPEC.json'):
        dest = output / name
        if not dest.exists():
            shutil.copyfile(source / name, dest)
        if file_sha(dest) != file_sha(source / name):
            raise ValueError('copied selection plan changed')
    fragments = []
    for path in sorted((source / 'fragments').glob('source-*/DONE.json')):
        fragments.extend(item for item in json.loads(path.read_text()) if item['arm'] in selected_arms)
    expected_rows = sum(manifest['arms'][name]['training_rows'] for name in args.arms)
    if sum(item['rows'] for item in fragments) != expected_rows:
        raise ValueError('fragment population does not cover the selected arms')
    jobs = [(str(source), str(output), item, parent_sha, args.seed, spec['max_fragment_bytes'])
            for item in fragments]
    # Bound the first two real pieces and verify exact payload readback before
    # submitting the remaining CPU work. They are reused by the full pass.
    canaries = sorted(jobs, key=lambda x: (source / x[2]['path']).stat().st_size, reverse=True)[:2]
    for task in canaries:
        shuffle_fragment(task)
    atomic_json(args.run_dir / 'remix_canary_verified.json',
                {'status': 'remix_canary_verified', 'pieces': [x[2] for x in canaries], 'spec': spec})
    print('REMIX_CANARY_VERIFIED', len(canaries), flush=True)
    if args.canary_only:
        return
    shuffled = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for index, future in enumerate(as_completed([pool.submit(shuffle_fragment, task) for task in jobs]), 1):
            shuffled.append(future.result())
            atomic_json(args.run_dir / 'remix_progress.json',
                        {'stage': 'permuting_fragments', 'done': index, 'total': len(jobs)})
            if index % 16 == 0 or index == len(jobs):
                print('FRAGMENTS_PERMUTED', index, len(jobs), flush=True)
    tasks = [(arm, bucket, [x for x in shuffled if x['arm'] == arm and x['bucket'] == bucket], str(output))
             for arm in sorted(selected_arms) for bucket in range(BUCKETS)]
    final = []
    with ProcessPoolExecutor(max_workers=args.merge_workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for index, result in enumerate(pool.map(finish_bucket, tasks), 1):
            final.append(result)
            atomic_json(args.run_dir / 'remix_progress.json',
                        {'stage': 'merging_shuffled_fragments', 'done': index, 'total': len(tasks)})
            print('REMIX_BUCKET_DONE', result['arm'], result['bucket'], flush=True)
    report = copy.deepcopy(manifest)
    for name, arm in report['arms'].items():
        if name in args.arms:
            buckets = [x for x in final if x['arm'] == name]
            if (sum(x['rows'] for x in buckets) != arm['training_rows'] or
                    sum(x['tail_repeats'] for x in buckets) != arm['tail_repeats']):
                raise ValueError('reordering changed the frozen training budget')
            arm['files'] = sorted([p for x in buckets for p in x['files']], key=lambda p: p['path'])
            arm['bytes'] = sum(x['bytes'] for x in arm['files'])
        else:
            # A new immutable manifest may reference the same unchanged bytes.
            # POSIX hard links avoid copying B/C's 620 GB just to rename them.
            for item in arm['files']:
                src, dest = source / item['path'], output / item['path']
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    os.link(src, dest)
                if not os.path.samefile(src, dest) or src.stat().st_size != item['bytes']:
                    raise ValueError('unchanged arm is not linked to its frozen source')
    report['ordering'] = spec
    report['limitations'].append('Selected arms uniformly permuted within existing verified balanced buckets; unchanged arms share immutable files with the parent.')
    if file_sha(source / 'MANIFEST.json') != parent_sha:
        raise ValueError('parent changed during reordering')
    atomic_json(output / 'MANIFEST.json', report)
    atomic_json(args.run_dir / 'recipes_remixed.json', report)
    print('RECIPES_REMIXED', args.arms, flush=True)


if __name__ == '__main__':
    main()
