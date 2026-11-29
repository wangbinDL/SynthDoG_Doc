"""Freeze a filtered whole-page SFT delivery on JFS without changing source data.

The intermediate shards retain a separate provenance index. A later balanced
training pack must apply post_exclude_ids.json before it is declared ready.
"""
import argparse
import collections
import hashlib
import html
import io
import json
import multiprocessing
import os
import random
import re
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

JFS = Path('/mnt/wangbin02-jfs')
MD_PROMPT = '<image>将图中的文档内容转换为 Markdown，保留标题层级、公式（用 $$ 包裹）和表格（用 HTML <table>）。'
FURNITURE = {'header', 'footer', 'page_number', 'abandon'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def clean_target(text):
    text = re.sub(r'(?m)^\s*!\[figure\]\(\)\s*$', '', text)
    return text.strip()


def normalized_text(text):
    text = html.unescape(re.sub(r'<[^>]+>', '', text))
    text = unicodedata.normalize('NFKC', text)
    return re.sub(r'[\s#*$`]+', '', text)


def text_sha(text):
    norm = normalized_text(text)
    return sha(norm.encode()) if len(norm) >= 120 else None


def gt_text(page):
    blocks = sorted(enumerate(page['layout_dets']), key=lambda pair: (
        pair[1].get('order') if isinstance(pair[1].get('order'), (int, float)) else pair[0]))
    return '\n\n'.join(b.get('text') or b.get('latex') or b.get('html') or ''
                       for _, b in blocks if b.get('category_type') not in FURNITURE and not b.get('ignore'))


def fingerprint_one(item):
    name, path = item
    return name, file_sha(path)


def fingerprints(run_dir):
    target = run_dir / 'eval_fingerprints.json'
    if target.exists():
        return json.loads(target.read_text())
    inputs = [
        ('official1651', JFS / 'benchmarks/OmniDocBench/OmniDocBench.json',
         JFS / 'benchmarks/OmniDocBench/images'),
        ('real1883', Path('/data/synthdog-doc/bench/runs/real1591/gt/real1591.json'),
         JFS / 'processed/synthdog_doc/realeval/v1/images'),
        ('synth900', Path('/data/synthdog-doc/bench/bench900/omnidocbench_gt.json'),
         JFS / 'processed/synthdog_doc/bench900/images'),
        ('synth1080', Path('/data/synthdog-doc/bench/bench1080/omnidocbench_gt.json'),
         JFS / 'processed/synthdog_doc/bench1080/pages'),
    ]
    image_paths, text_hashes, names, source = [], {}, set(), []
    expected = {'official1651': 1651, 'real1883': 1883, 'synth900': 900, 'synth1080': 1080}
    for dataset, gt, image_root in inputs:
        pages = json.loads(gt.read_text())
        assert len(pages) == expected[dataset], (dataset, len(pages))
        source.append({'dataset': dataset, 'gt': str(gt), 'gt_sha256': file_sha(gt), 'pages': len(pages)})
        for page in pages:
            name = Path(page['page_info']['image_path']).name
            names.add(Path(name).stem)
            candidates = [image_root / name, image_root / name.split('__')[1] / name] if '__' in name else [image_root / name]
            if dataset == 'real1883':
                candidates += [Path('/data/synthdog-doc/evalset/pages/images') / name.split('__')[1] / name]
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                raise FileNotFoundError((dataset, name, [str(p) for p in candidates]))
            image_paths.append((dataset + ':' + name, path))
            # Shared synthetic content packs are an in-domain diagnostic; do not
            # claim template independence by deleting individual repeated texts.
            if dataset in {'official1651', 'real1883'}:
                h = text_sha(gt_text(page))
                if h:
                    text_hashes.setdefault(h, []).append(dataset + ':' + name)
    with ProcessPoolExecutor(max_workers=8) as pool:
        image_hashes = {}
        for name, h in pool.map(fingerprint_one, image_paths, chunksize=16):
            image_hashes.setdefault(h, []).append(name)
    overlap = json.loads(Path('/data/synthdog-doc/portal_src/train_overlap.json').read_text())
    result = {'sources': source, 'names': sorted(names), 'image_sha256': image_hashes,
              'text_sha256': text_hashes,
              'known_overlap': [v['name'] for v in overlap['production_pages_with_eval_text']],
              'limitations': 'Exact encoded-image/normalized-full-text and known page exclusions; no claim of complete PDF-level or near-duplicate decontamination.'}
    target.write_text(json.dumps(result, ensure_ascii=False))
    return result


def rows_from_source(source):
    kind, filename = source
    p = Path(filename)
    if kind == 'prod200k':
        for batch in pq.ParquetFile(p).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                yield kind, str(p), row
    else:
        meta = json.loads(p.with_suffix('.meta.json').read_text())
        yield kind, str(p), {'name': p.stem, 'lang': meta['lang'], 'doc_type': meta['doc_type'],
                            'branch': meta['degrade']['branch'], 'width': meta['size'][0], 'height': meta['size'][1],
                            'markdown': p.with_suffix('.md').read_text(), 'image': p.read_bytes()}


def schema():
    return pa.schema([
        ('messages', pa.list_(pa.struct([('role', pa.string()), ('content', pa.string())]))),
        ('images', pa.list_(pa.struct([('bytes', pa.binary()), ('path', pa.string())]))),
        ('record_id', pa.string()), ('element', pa.string()),
    ])


def prepare_shard(task):
    index, sources, output, fp_path = task
    pa.set_cpu_count(1)
    fp = json.loads(Path(fp_path).read_text())
    excluded_names = set(fp['names'])
    known = set(fp['known_overlap'])
    out = Path(output)
    parquet = out / 'shards' / f'part-{index:04d}.parquet'
    sidecar = out / 'index' / f'part-{index:04d}.jsonl'
    stats_path = out / 'index' / f'part-{index:04d}.stats.json'
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        assert file_sha(parquet) == stats['sha256'], 'completed shard changed'
        return stats
    if parquet.exists() or sidecar.exists():
        raise RuntimeError(f'incomplete shard requires investigation: {parquet}')
    counts = collections.Counter()
    buckets = collections.Counter()
    buffer = []
    image_decode_samples = 0
    writer = pq.ParquetWriter(str(parquet) + '.tmp', schema(), compression='zstd', compression_level=1)
    with Path(str(sidecar) + '.tmp').open('w') as index_out:
        for source in sources:
            for kind, source_path, row in rows_from_source(source):
                counts['input'] += 1
                name = row['name']
                if name in known:
                    counts['known_real_overlap'] += 1
                    continue
                if name in excluded_names:
                    counts['eval_name_overlap'] += 1
                    continue
                target = clean_target(row['markdown'])
                if not target:
                    counts['empty_target'] += 1
                    continue
                th = text_sha(target)
                if th and th in fp['text_sha256']:
                    counts['eval_full_text_overlap'] += 1
                    continue
                image = row['image']
                ih = sha(image)
                if ih in fp['image_sha256']:
                    counts['eval_image_overlap'] += 1
                    continue
                with Image.open(io.BytesIO(image)) as im:
                    if im.size != (row['width'], row['height']):
                        raise ValueError(f'image dimensions disagree: {name}')
                    if image_decode_samples < 4:
                        im.load()
                        image_decode_samples += 1
                rid = f'sdd:{kind}:{name}'
                buffer.append({'messages': [{'role': 'user', 'content': MD_PROMPT},
                                             {'role': 'assistant', 'content': target}],
                               'images': [{'bytes': image, 'path': None}], 'record_id': rid, 'element': 'markdown'})
                index_row = {'record_id': rid, 'name': name, 'source': source_path, 'source_kind': kind,
                             'lang': row['lang'], 'doc_type': row['doc_type'], 'branch': row['branch'],
                             'width': row['width'], 'height': row['height'], 'image_sha256': ih,
                             'target_sha256': sha(target.encode()), 'normalized_text_sha256': th,
                             'target_chars': len(target)}
                index_out.write(json.dumps(index_row, ensure_ascii=False) + '\n')
                counts['accepted'] += 1
                buckets['lang:' + row['lang']] += 1
                buckets['type:' + row['doc_type']] += 1
                buckets['branch:' + row['branch']] += 1
                if len(buffer) >= 64:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=schema()), row_group_size=64)
                    buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema()), row_group_size=64)
    writer.close()
    Path(str(parquet) + '.tmp').replace(parquet)
    Path(str(sidecar) + '.tmp').replace(sidecar)
    stats = {'shard': parquet.name, 'counts': dict(counts), 'buckets': dict(buckets),
             'image_decode_samples': image_decode_samples, 'bytes': parquet.stat().st_size,
             'sha256': file_sha(parquet)}
    assert pq.ParquetFile(parquet).metadata.num_rows == counts['accepted']
    stats_path.write_text(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--shards', type=int, default=128)
    ap.add_argument('--canary', action='store_true')
    a = ap.parse_args()
    assert os.path.ismount(JFS), 'refuse to create data under an unmounted JFS path'
    out, run_dir = Path(a.out), Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'shards').mkdir(exist_ok=True)
    (out / 'index').mkdir(exist_ok=True)
    fingerprints(run_dir)
    fp_path = run_dir / 'eval_fingerprints.json'
    prod = sorted((JFS / 'processed/synthdog_doc/prod200k').glob('g*/shards/*.parquet'))
    v6 = sorted((JFS / 'processed/synthdog_doc/sdd-v6/pages').glob('*.jpg'))
    if a.canary:
        # Cover all four production groups and the v6 delivery.
        selected = []
        for group in range(1, 5):
            group_paths = [p for p in prod if f'/g{group}/' in str(p)]
            selected += group_paths[::max(1, len(group_paths) // 8)][:8]
        prod = selected
        v6 = v6[::max(1, len(v6) // 32)][:32]
    sources = [('prod200k', str(p)) for p in prod] + [('v6', str(p)) for p in v6]
    random.Random(42).shuffle(sources)
    nshards = min(a.shards, len(sources))
    spec = {'sources': sources, 'nshards': nshards, 'canary': a.canary, 'code_sha256': file_sha(__file__),
            'eval_fingerprints_sha256': file_sha(fp_path)}
    spec_file = out / 'BUILD_SPEC.json'
    if spec_file.exists():
        assert json.loads(spec_file.read_text()) == spec, 'refuse to mix different build versions'
    else:
        spec_file.write_text(json.dumps(spec, indent=2))
    tasks = [(i, sources[i::nshards], str(out), str(fp_path)) for i in range(nshards)]
    all_stats = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        futures = [pool.submit(prepare_shard, task) for task in tasks]
        for future in as_completed(futures):
            stats = future.result()
            all_stats.append(stats)
            print(json.dumps({'done_shards': len(all_stats), 'total_shards': nshards, 'shard': stats['shard'],
                              'counts': stats['counts'], 'elapsed_sec': round(time.time() - start)}), flush=True)
    seen_ids, seen_images, post_exclude = set(), {}, []
    for p in sorted((out / 'index').glob('*.jsonl')):
        for line in p.open():
            row = json.loads(line)
            assert row['record_id'] not in seen_ids, f'duplicate record_id: {row["record_id"]}'
            seen_ids.add(row['record_id'])
            old = seen_images.get(row['image_sha256'])
            if old:
                if old[1] != row['target_sha256']:
                    raise ValueError(f'identical image has conflicting targets: {old[0]}, {row["record_id"]}')
                post_exclude.append(row['record_id'])
            else:
                seen_images[row['image_sha256']] = (row['record_id'], row['target_sha256'])
    (out / 'post_exclude_ids.json').write_text(json.dumps(post_exclude))
    counts, buckets = collections.Counter(), collections.Counter()
    for stats in all_stats:
        counts.update(stats['counts'])
        buckets.update(stats['buckets'])
    manifest = {'status': 'filtered_intermediate', 'canary': a.canary, 'counts': dict(counts),
                'post_exclude_exact_duplicates': len(post_exclude), 'eligible_rows': counts['accepted'] - len(post_exclude),
                'buckets_before_global_dedup': dict(buckets), 'input_sources': len(sources),
                'sample_decode_count': sum(s['image_decode_samples'] for s in all_stats),
                'bytes': sum(s['bytes'] for s in all_stats), 'files': sorted(all_stats, key=lambda s: s['shard']),
                'spec_sha256': file_sha(spec_file), 'fingerprints_sha256': file_sha(fp_path),
                'limitations': 'Exact duplicate and known overlap checks only; synthetic template/content-pack overlap remains. Length filtering and balanced train packing are required next.'}
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (run_dir / ('synthetic_canary.json' if a.canary else 'synthetic_delivery.json')).write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
