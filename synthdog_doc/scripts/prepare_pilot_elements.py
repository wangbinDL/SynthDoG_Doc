"""Derive block recognition and page-layout supervision from frozen page IDs.

All geometry is measured after page degradation. A separate sidecar records
the original polygon, exclusive crop box, source category and parent page.
No benchmark annotation is used to construct a training example.
"""
import argparse
import collections
import hashlib
import io
import json
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from prepare_pilot_synthetic import JFS, file_sha, schema

VERSION = 'sdd-elements-v2'
PROMPTS = {
    'text': '<image>识别图中的文字，只输出文字内容。',
    'formula': '<image>识别图中的公式，用 LaTeX 输出，只输出公式本身。',
    'table': '<image>识别图中的表格，用 HTML 输出，只输出 <table> 标签内容。',
    'layout': '<image>检测图中的版面元素，输出每个元素的类别和位置。',
}
TYPE_MAP = {
    'text_block': 'text', 'title': 'title', 'table': 'table',
    'equation_isolated': 'equation', 'equation_caption': 'caption',
    'figure': 'image', 'figure_caption': 'image_caption',
    'table_caption': 'table_caption', 'table_footnote': 'table_footnote',
    'figure_footnote': 'image_footnote', 'page_footnote': 'page_footnote',
    'reference': 'ref_text', 'code_txt': 'code',
    'header': 'header', 'footer': 'footer', 'page_number': 'page_number',
    'abandon': 'discarded',
}
NO_RECOGNITION = {'header', 'footer', 'page_number', 'abandon', 'figure'}
CAPS = {'text': 8, 'formula': 8}


def bounds(poly, width, height, clip_detection=False):
    if not isinstance(poly, list) or len(poly) != 8:
        raise ValueError('polygon_shape')
    values = [float(v) for v in poly]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('polygon_nonfinite')
    xs, ys = values[::2], values[1::2]
    box = [min(xs), min(ys), max(xs), max(ys)]
    outside = box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height
    if outside and not clip_detection:
        raise ValueError('target_outside_page')
    area = abs(sum(xs[i] * ys[(i + 1) % 4] - xs[(i + 1) % 4] * ys[i] for i in range(4))) / 2
    if area < 4 or box[2] - box[0] < 2 or box[3] - box[1] < 2:
        raise ValueError('degenerate_polygon')
    if clip_detection:
        box = [max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])]
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            raise ValueError('no_visible_box')
    return box


def crop_box(box, width, height, padding=2):
    return [max(0, math.floor(box[0]) - padding), max(0, math.floor(box[1]) - padding),
            min(width, math.ceil(box[2]) + padding), min(height, math.ceil(box[3]) + padding)]


def target_for(block):
    category = block['category_type']
    if category in NO_RECOGNITION or block.get('ignore'):
        return None, None, None
    if category == 'table':
        return 'table', (block.get('html') or '').strip(), 'html'
    if category == 'equation_isolated':
        return 'formula', (block.get('latex') or '').strip(), 'latex'
    if category in TYPE_MAP:
        return 'text', (block.get('text') or '').strip(), 'text'
    raise ValueError('unknown_category:' + category)


def stable_key(page_id, block):
    raw = f'42:{page_id}:{block.get("anno_id")}:{block.get("order")}'.encode()
    return hashlib.sha256(raw).hexdigest()


def choose_blocks(page_id, candidates):
    chosen = []
    for task in ['text', 'formula', 'table']:
        group = [v for v in candidates if v['task'] == task]
        group.sort(key=lambda v: stable_key(page_id, v['block']))
        cap = CAPS.get(task, len(group))
        priority = []
        if task == 'text':
            for role in ['title', 'caption', 'footnote']:
                found = next((v for v in group if role in v['block']['category_type'] and v not in priority), None)
                if found:
                    priority.append(found)
        chosen.extend((priority + [v for v in group if v not in priority])[:cap])
    return sorted(chosen, key=lambda v: (v['block'].get('order', 0), v['index']))


def derive(row, parent, stats):
    width, height = row['width'], row['height']
    odb = json.loads(row['odb']) if isinstance(row['odb'], str) else row['odb']
    blocks = odb['layout_dets']
    layout, candidates = [], []
    layout_valid = True
    for index, block in enumerate(blocks):
        category = block['category_type']
        stats['category:' + category] += 1
        if block.get('ignore'):
            stats['ignored_blocks'] += 1
            continue
        try:
            if category not in TYPE_MAP:
                raise ValueError('unknown_category:' + category)
            box = bounds(block['poly'], width, height, clip_detection=True)
            order = int(block.get('order', index))
            layout.append({'type': TYPE_MAP[category],
                           'bbox': [round(box[0] / width, 6), round(box[1] / height, 6),
                                    round(box[2] / width, 6), round(box[3] / height, 6)],
                           'angle': 0, 'order': order})
            task, target, field = target_for(block)
            if task:
                try:
                    box = bounds(block['poly'], width, height)
                except ValueError as exc:
                    # Detection supervises the visible region; recognition may
                    # never use complete text paired with a clipped target.
                    stats['crop_excluded:' + str(exc)] += 1
                    continue
                if not target:
                    stats['empty_target:' + task] += 1
                    continue
                if task == 'table' and not (target.startswith('<table') and target.endswith('</table>')):
                    stats['incomplete_html'] += 1
                    continue
                candidates.append({'index': index, 'block': block, 'box': box,
                                   'task': task, 'target': target, 'field': field})
        except (TypeError, ValueError, KeyError) as exc:
            stats['bad_geometry_or_type:' + str(exc)] += 1
            if str(exc) != 'no_visible_box':
                layout_valid = False
    page_id = parent['record_id']
    def record(task, suffix, target, image):
        return {'messages': [{'role': 'user', 'content': PROMPTS[task]},
                             {'role': 'assistant', 'content': target}],
                'images': [{'bytes': image, 'path': None}],
                'record_id': page_id + ':' + suffix, 'element': task}
    if layout_valid and layout:
        layout.sort(key=lambda b: b['order'])
        yield record('layout', 'layout', json.dumps(layout, ensure_ascii=False), row['image']), {
            'page_uid': page_id, 'task': 'layout', 'source': parent['source'], 'n_blocks': len(layout)}
    else:
        stats['pages_without_complete_layout'] += 1
    chosen = choose_blocks(page_id, candidates)
    stats['eligible_crops'] += len(candidates)
    stats['cap_excluded_crops'] += len(candidates) - len(chosen)
    with Image.open(io.BytesIO(row['image'])) as original:
        im = original.convert('RGB')
        if im.size != (width, height):
            raise ValueError('page_dimensions_disagree:' + page_id)
        for item in chosen:
            block = item['block']
            box = crop_box(item['box'], width, height)
            cropped = im.crop(box)
            buf = io.BytesIO()
            cropped.save(buf, format='WEBP', lossless=True, method=1)
            data = buf.getvalue()
            task = item['task']
            out = record(task, f'block-{item["index"]:04d}-{task}', item['target'], data)
            yield out, {'page_uid': page_id, 'task': task, 'source': parent['source'],
                        'anno_id': block.get('anno_id'), 'block_index': item['index'],
                        'source_category': block['category_type'], 'mapped_type': TYPE_MAP[block['category_type']],
                        'source_order': block.get('order'), 'poly_page_px': block['poly'],
                        'bbox_page_px': item['box'], 'crop_xyxy_exclusive': box,
                        'page_width': width, 'page_height': height, 'width': cropped.width, 'height': cropped.height,
                        'target_field': item['field'], 'image_sha256': hashlib.sha256(data).hexdigest(),
                        'target_sha256': hashlib.sha256(item['target'].encode()).hexdigest()}


def source_rows(path, kind):
    path = Path(path)
    if kind == 'prod200k':
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            yield from batch.to_pylist()
    else:
        meta = json.loads(path.with_suffix('.meta.json').read_text())
        yield {'name': path.stem, 'width': meta['size'][0], 'height': meta['size'][1],
               'image': path.read_bytes(), 'odb': json.loads(path.with_suffix('.json').read_text())}


def build_part(task):
    part, index_path, output, limit, preview = task
    pa.set_cpu_count(1)
    out = Path(output)
    stats_path = out / 'index' / f'part-{part:04d}.stats.json'
    dest = out / 'shards' / f'part-{part:04d}.parquet'
    if stats_path.exists():
        old = json.loads(stats_path.read_text())
        assert file_sha(dest) == old['sha256']
        return old
    grouped = collections.defaultdict(dict)
    for line in Path(index_path).read_text().splitlines():
        parent = json.loads(line)
        grouped[(parent['source_kind'], parent['source'])][parent['name']] = parent
    counts = collections.Counter()
    writer = pq.ParquetWriter(str(dest) + '.tmp', schema(), compression='zstd', compression_level=1)
    sidecar = out / 'index' / f'part-{part:04d}.jsonl'
    buffer, tiles, seen = [], [], set()
    with Path(str(sidecar) + '.tmp').open('w') as index_out:
        for (kind, source), parents in grouped.items():
            for row in source_rows(source, kind):
                if row['name'] not in parents:
                    continue
                if limit and counts['pages'] >= limit:
                    break
                parent = parents[row['name']]
                seen.add(parent['record_id'])
                counts['pages'] += 1
                for record, provenance in derive(row, parent, counts):
                    buffer.append(record)
                    provenance.update(record_id=record['record_id'], version=VERSION,
                                      lang=parent['lang'], doc_type=parent['doc_type'], branch=parent['branch'])
                    index_out.write(json.dumps(provenance, ensure_ascii=False) + '\n')
                    counts['rows'] += 1
                    counts['task:' + record['element']] += 1
                    if preview and record['element'] != 'layout' and len(tiles) < 12:
                        with Image.open(io.BytesIO(record['images'][0]['bytes'])) as crop:
                            crop.thumbnail((540, 230))
                            tile = Image.new('RGB', (560, 270), 'white')
                            tile.paste(crop, (10, 30))
                            label = f'{parent["lang"]} {parent["doc_type"]} {parent["branch"]} {record["element"]}'
                            ImageDraw.Draw(tile).text((10, 7), label, fill='black')
                            tiles.append(tile)
                    if len(buffer) >= 32:
                        writer.write_table(pa.Table.from_pylist(buffer, schema=schema()), row_group_size=32)
                        buffer.clear()
            if limit and counts['pages'] >= limit:
                break
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=schema()), row_group_size=32)
    writer.close()
    Path(str(dest) + '.tmp').replace(dest)
    Path(str(sidecar) + '.tmp').replace(sidecar)
    if not limit:
        expected = {p['record_id'] for parents in grouped.values() for p in parents.values()}
        assert seen == expected, ('parent_page_coverage', len(seen), len(expected))
    if tiles:
        sheet = Image.new('RGB', (1120, 270 * math.ceil(len(tiles) / 2)), '#eeeeee')
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % 2) * 560, (i // 2) * 270))
        sheet.save(Path(preview) / f'crops-{part:04d}.jpg', quality=92)
    stats = {'shard': dest.name, 'counts': dict(counts), 'bytes': dest.stat().st_size, 'sha256': file_sha(dest)}
    assert pq.ParquetFile(dest).metadata.num_rows == counts['rows']
    stats_path.write_text(json.dumps(stats, indent=2))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pages', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--canary', action='store_true')
    ap.add_argument('--run-dir', required=True)
    a = ap.parse_args()
    assert os.path.ismount(JFS), 'JFS must be mounted'
    out, run = Path(a.out), Path(a.run_dir)
    for folder in [out / 'shards', out / 'index']:
        folder.mkdir(parents=True, exist_ok=True)
    preview = run / 'crop-preview' if a.canary else None
    if preview:
        preview.mkdir(exist_ok=True)
    files = sorted((Path(a.pages) / 'index').glob('part-*.jsonl'))
    if a.canary:
        files = files[::8]
    spec = {'version': VERSION, 'source': a.pages, 'caps': CAPS, 'padding_px': 2,
            'canary': a.canary, 'code_sha256': file_sha(__file__)}
    sp = out / 'BUILD_SPEC.json'
    if sp.exists():
        assert json.loads(sp.read_text()) == spec, 'build version changed'
    else:
        sp.write_text(json.dumps(spec, indent=2))
    tasks = [(i, str(p), str(out), 8 if a.canary else 0, str(preview) if preview else None)
             for i, p in enumerate(files)]
    results = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(build_part, task) for task in tasks]):
            result = future.result()
            results.append(result)
            print(json.dumps({'completed_parts': len(results), **result}, ensure_ascii=False), flush=True)
    total = collections.Counter()
    for item in results:
        total.update(item['counts'])
    summary = {'status': 'derived_intermediate', 'spec': spec, 'counts': dict(total),
               'bytes': sum(x['bytes'] for x in results), 'parts': sorted(results, key=lambda v: v['shard'])}
    (out / 'MANIFEST.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (run / ('elements_canary.json' if a.canary else 'elements_delivery.json')).write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print('ELEMENTS_DONE', json.dumps(dict(total), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
