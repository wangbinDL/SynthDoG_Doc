"""Audit every training image and target without copying image payloads.

The length gate is conservative: the model tokenizer renders the actual chat
template, and rounded-up image dimensions bound the visual tokens. The bound
is calibrated separately against ms-swift's processor; it is not reported as
an exact pixel-processor pass. Every image is fully decoded.
"""
import argparse
import collections
import copy
import hashlib
import io
import json
import math
import multiprocessing
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from prepare_pilot_synthetic import JFS, file_sha, text_sha

TOKENIZER = None
FP = None
SPECIAL = re.compile(r'<\|(?:image_pad|vision_start|vision_end|video_pad|im_start|im_end|endoftext)\|>')
AUDIT_SCHEMA = pa.schema([
    ('source', pa.string()), ('row', pa.int64()), ('record_id', pa.string()),
    ('element', pa.string()), ('parent_page', pa.string()), ('document_id', pa.string()),
    ('image_sha256', pa.string()), ('target_sha256', pa.string()),
    ('status', pa.string()), ('width', pa.int32()), ('height', pa.int32()),
    ('length_upper', pa.int32()), ('visual_tokens_upper', pa.int32()),
    ('target_tokens', pa.int32()),
])


def visual_bound(width, height):
    if min(width, height) < 1 or max(width, height) / min(width, height) > 200:
        raise ValueError('unsupported_image_aspect')
    if width * height > 4000000:
        ratio = math.sqrt(4000000 / (width * height))
        width, height = max(1, int(width * ratio)), max(1, int(height * ratio))
    # Swift first caps pixels, then its Qwen processor rounds to 32-pixel
    # multiples. Ceil bounds that rounding. 256 also bounds small-image upscaling.
    return max(256, math.ceil(width / 32) * math.ceil(height / 32))


def init_worker(fp_path):
    global TOKENIZER, FP
    from transformers import AutoTokenizer
    pa.set_cpu_count(1)
    TOKENIZER = AutoTokenizer.from_pretrained(str(JFS / 'models/Qwen3.5-4B'), local_files_only=True)
    FP = json.loads(Path(fp_path).read_text())


def audit_row(row, source, rownum, family):
    raw_id = str(row.get('record_id') or '')
    element = str(row.get('element') or '')
    document = raw_id.split(':')[0] if raw_id.startswith('book_') else None
    parent = raw_id.rsplit(':', 1)[0] if family == 'elements' else raw_id
    rec = dict(source=source, row=rownum, record_id=raw_id, element=element,
               parent_page=parent, document_id=document, image_sha256=None, target_sha256=None,
               width=None, height=None, length_upper=None, visual_tokens_upper=None, target_tokens=None)
    try:
        messages = copy.deepcopy(row['messages'])
        if len(messages) != 2 or [v.get('role') for v in messages] != ['user', 'assistant']:
            raise ValueError('unexpected_message_roles')
        prompt, target = [v['content'].strip() for v in messages]
        if not raw_id or element not in {'text', 'formula', 'table', 'layout', 'markdown'}:
            raise ValueError('invalid_identity_or_task')
        if not target:
            raise ValueError('empty_target')
        if prompt.count('<image>') != 1 or '<image>' in target or SPECIAL.search(prompt + target):
            raise ValueError('special_token_literal_or_image_count')
        if len(row['images']) != 1:
            raise ValueError('image_count')
        image = row['images'][0]['bytes']
        rec['image_sha256'] = hashlib.sha256(image).hexdigest()
        rec['target_sha256'] = hashlib.sha256(target.encode()).hexdigest()
        if rec['image_sha256'] in FP['image_sha256']:
            raise ValueError('eval_image_overlap')
        th = text_sha(target)
        if th and th in FP['text_sha256']:
            raise ValueError('eval_text_overlap')
        with Image.open(io.BytesIO(image)) as im:
            rec['width'], rec['height'] = im.size
            im.load()
        if element == 'layout':
            labels = json.loads(target)
            if not isinstance(labels, list) or not labels:
                raise ValueError('empty_or_invalid_layout')
            for label in labels:
                box = label.get('bbox', [])
                if len(box) != 4 or not all(isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 1 for x in box):
                    raise ValueError('invalid_layout_bbox')
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError('degenerate_layout_bbox')
        target_tokens = len(TOKENIZER.encode(target, add_special_tokens=False)) + 2
        rec['target_tokens'] = target_tokens
        if target_tokens > 8192:
            raise ValueError('answer_exceeds_8192')
        messages[0]['content'] = prompt.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
        messages[1]['content'] = target
        encoded = TOKENIZER.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
        if hasattr(encoded, 'keys'):
            encoded = encoded['input_ids']
        visual = visual_bound(rec['width'], rec['height'])
        rec['visual_tokens_upper'] = visual
        rec['length_upper'] = len(encoded) - 1 + visual
        if rec['length_upper'] > 16384:
            raise ValueError('context_exceeds_16384')
        rec['status'] = 'ok'
    except Exception as exc:
        rec['status'] = str(exc)[:160] if isinstance(exc, ValueError) else type(exc).__name__ + ':' + str(exc)[:140]
    return rec


def audit_part(task):
    index, filename, family, output = task
    dest = Path(output) / f'part-{index:04d}.parquet'
    stats_path = dest.with_suffix('.stats.json')
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        assert file_sha(dest) == stats['sha256']
        return stats
    counts = collections.Counter()
    writer = pq.ParquetWriter(str(dest) + '.tmp', AUDIT_SCHEMA, compression='zstd')
    total = 0
    started = time.time()
    for batch in pq.ParquetFile(filename).iter_batches(batch_size=32):
        results = []
        for row in batch.to_pylist():
            rec = audit_row(row, filename, total, family)
            total += 1
            counts['input:' + row['element']] += 1
            counts['status:' + rec['status']] += 1
            results.append(rec)
        writer.write_table(pa.Table.from_pylist(results, schema=AUDIT_SCHEMA))
    writer.close()
    Path(str(dest) + '.tmp').replace(dest)
    stats = {'part': index, 'source': filename, 'rows': total, 'counts': dict(counts),
             'seconds': time.time() - started, 'sha256': file_sha(dest)}
    stats_path.write_text(json.dumps(stats, indent=2))
    return stats


def extend_fingerprints(source, dest):
    result = json.loads(Path(source).read_text())
    for item in result['sources']:
        if item['dataset'] not in {'official1651', 'real1883'}:
            continue
        for page in json.loads(Path(item['gt']).read_text()):
            for block in page['layout_dets']:
                text = block.get('text') or block.get('latex') or block.get('html') or ''
                th = text_sha(text)
                if th:
                    result['text_sha256'].setdefault(th, []).append(item['dataset'] + ':' + page['page_info']['image_path'])
    Path(dest).write_text(json.dumps(result, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--family', choices=['real', 'synthetic', 'elements'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    assert os.path.ismount(JFS)
    out, run = Path(a.out), Path(a.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    fp = out / 'eval_fingerprints.json'
    if not fp.exists():
        extend_fingerprints(run / 'eval_fingerprints.json', fp)
    paths = sorted(Path(a.source).glob('*.parquet'))
    assert paths, 'empty source'
    spec = {'source': a.source, 'family': a.family, 'code_sha256': file_sha(__file__),
            'fingerprints_sha256': file_sha(fp), 'max_pixels': 4000000,
            'context_limit': 16384, 'answer_limit': 8192, 'images_fully_decoded': True,
            'length_method': 'exact model chat tokenizer plus conservative visual-token upper bound'}
    sp = out / 'BUILD_SPEC.json'
    if sp.exists():
        assert json.loads(sp.read_text()) == spec, 'audit version changed'
    else:
        sp.write_text(json.dumps(spec, indent=2))
    stats = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=init_worker, initargs=(str(fp),)) as pool:
        futures = [pool.submit(audit_part, (i, str(path), a.family, str(out))) for i, path in enumerate(paths)]
        for future in as_completed(futures):
            item = future.result()
            stats.append(item)
            total = collections.Counter()
            for v in stats:
                total.update(v['counts'])
            report = {'family': a.family, 'completed_parts': len(stats), 'total_parts': len(paths),
                      'rows': sum(v['rows'] for v in stats), 'counts': dict(total), 'time': time.time()}
            (run / ('audit_' + a.family + '_progress.json')).write_text(json.dumps(report, indent=2))
            print(json.dumps(report), flush=True)
    report.update(spec=spec, parts=stats, status='audit_complete')
    (out / 'MANIFEST.json').write_text(json.dumps(report, indent=2))
    (run / ('audit_' + a.family + '.json')).write_text(json.dumps(report, indent=2))
    print('AUDIT_DONE', a.family, flush=True)


if __name__ == '__main__':
    main()
