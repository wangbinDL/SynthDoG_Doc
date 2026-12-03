"""Measure which annotated regions the *submitted* second-stage OCR crops reached.

Retain every page. This is a localization recall diagnostic for text_block,
equation_isolated and table, not precision, OCR accuracy, or an official ODB metric.
Use the frozen runtime to recover padded crop bounds and validate the IDs/order
against the saved recognition requests. Predictions are never recomputed with a model.
"""
import argparse
import hashlib
import importlib
import io
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

TARGETS = {'text_block': 'text', 'equation_isolated': 'formula', 'table': 'table'}
THRESHOLDS = (0.5, 0.75)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def pairs(items):
    out = dict(items)
    need(len(out) == len(items), 'duplicate JSON key')
    return out


def verified(path, sha, *, lines=False):
    blob = path.read_bytes()
    need(digest(blob) == sha, f'bytes differ: {path.name}')
    if lines:
        return [json.loads(x, object_pairs_hook=pairs) for x in blob.splitlines()]
    return json.loads(blob, object_pairs_hook=pairs)


def by_key(rows, key):
    out = {}
    for row in rows:
        k = key(row)
        need(isinstance(k, str) and k and k not in out, 'empty or repeated key')
        out[k] = row
    return out


def targets(page, actual, counts):
    x, y = actual
    info = page['page_info']
    w, h = info['width'], info['height']
    need(all(type(z) is int and z > 0 for z in (w, h, x, y)), 'invalid dimensions')
    # An image in a different pixel frame could give plausible numbers in the wrong place.
    need((w, h) == actual, f'GT and actual image dimensions differ: {w}x{h} vs {x}x{y}')
    out = {t: [] for t in TARGETS.values()}
    for block in page['layout_dets']:
        typ = block['category_type']
        if typ not in TARGETS:
            continue
        if block.get('ignore', False):
            counts['ignored:'+typ] += 1
            continue
        poly = block['poly']
        need(len(poly) == 8 and all(type(v) in (float, int) and math.isfinite(v) for v in poly),
             'invalid GT polygon')
        bounds = [min(poly[::2]), min(poly[1::2]), max(poly[::2]), max(poly[1::2])]
        box = [max(bounds[0], 0), max(bounds[1], 0), min(bounds[2], w), min(bounds[3], h)]
        if box[2] <= box[0] or box[3] <= box[1]:
            counts['no_visible_area:'+typ] += 1
            continue
        counts['eligible:'+typ] += 1
        counts['partly_clipped:'+typ] += int(bounds != box)
        out[TARGETS[typ]].append(box)
    return out


def iou(truth, preds):
    if not len(truth) or not len(preds):
        return np.zeros((len(truth), len(preds)), dtype=float)
    a, b = np.asarray(truth, dtype=float), np.asarray(preds, dtype=float)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    both = np.maximum(hi - lo, 0).prod(axis=2)
    union = (a[:, 2:]-a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:]-b[:, :2]).prod(axis=1)[None, :] - both
    need(np.all(union > 0), 'invalid rectangle in IoU')
    return both / union


def matches(matrix, threshold):
    if matrix.size == 0:
        return 0
    adj = matrix >= threshold
    # Maximize the number of above-threshold pairs, not their summed IoU.
    assigned = maximum_bipartite_matching(csr_matrix(adj), perm_type='column')
    n = int(np.count_nonzero(assigned >= 0))
    r, c = linear_sum_assignment(adj.astype('int8'), maximize=True)
    need(n == int(np.count_nonzero(adj[r, c])), 'matching implementations disagree')
    return n


def replay(rid, text, size, recorded, parser, cutter, pad):
    out = {t: [] for t in TARGETS.values()}
    keys = {}
    for idx, (order, _, task, block) in enumerate(cutter.plan_blocks(parser.parse_layout(text))):
        if task.startswith('skip:'):
            continue
        need(task in out, 'unexpected crop task')
        box = cutter._crop_box(block.get('bbox') or [], *size, pad)
        if box is not None:
            keys[f'{rid}#{idx}#{task}'] = order
            out[task].append(box)
    need(keys == recorded, 'replayed crop IDs, task or reading-order value differ from submitted requests: '+rid)
    return out


def measure(planfile, contract, runtime, inference, reports):
    plan_bytes = planfile.read_bytes()
    plan = json.loads(plan_bytes, object_pairs_hook=pairs)
    need(plan['protocol'] == 'pilot_ocr_crop_recall_v1' and plan['target_to_request'] == TARGETS and
         tuple(plan['thresholds']) == THRESHOLDS, 'different localization protocol')
    cfg = verified(contract/'MANIFEST.json', plan['contract_sha256'])
    crop = cfg['settings']['two_stage']['crop']
    need(cfg['status'] == 'frozen' and crop['record_key'] == 'index' and crop['pad_pixels'] == 4 and
         crop['layout_source'] == 'same_model_prediction', 'different inference contract')
    for name, sha in cfg['runtime']['files'].items():
        need(digest((runtime/name).read_bytes()) == sha, 'frozen runtime mismatch: '+name)
    sys.path.insert(0, str(runtime.resolve()))
    parser = importlib.import_module('pilot_twostage')
    cutter = importlib.import_module('ts_build')
    for module in (parser, cutter, sys.modules['docparse.evaluate.twostage_build']):
        need(Path(module.__file__).resolve().is_relative_to(runtime.resolve()), 'wrong parser/cutter imported')
    need(cutter.TS_RECORD_KEY == 'index', 'wrong crop ID mode')
    pages = verified(contract/'pages.jsonl', cfg['population_sha256'], lines=True)
    by_key(pages, lambda p: p['record_id'])
    need(len(pages) == cfg['total_pages'], 'missing evaluation pages')
    facts, truth, populations, sizes = {}, {}, {}, {}
    for ds, n in plan['datasets'].items():
        frozen = cfg['datasets'][ds]
        need(Path(frozen['gt']) == contract/'gt'/f'{ds}.json' and frozen['pages'] == n, 'different GT set')
        gt = by_key(verified(Path(frozen['gt']), frozen['gt_sha256']), lambda g: Path(g['page_info']['image_path']).name)
        subset = by_key((p for p in pages if p['dataset'] == ds), lambda p: p['name'])
        need(gt.keys() == subset.keys() and len(subset) == n, 'GT and inference page sets differ')
        stats = Counter()

        def dimensions(item):
            page, filename = item
            blob = Path(page['image']).read_bytes()
            need(len(blob) == page['image_bytes'] and digest(blob) == page['image_sha256'], 'different page image')
            with Image.open(io.BytesIO(blob)) as im:
                return filename, im.size

        with ThreadPoolExecutor(max_workers=4) as pool:
            for name, size in pool.map(dimensions, ((p, k) for k, p in subset.items())):
                rid = subset[name]['record_id']
                sizes[rid], populations[rid] = size, ds
                truth[rid] = targets(gt[name], size, stats)
        facts[ds] = {'pages': n, 'gt_sha256': frozen['gt_sha256'], 'gt_counts': dict(sorted(stats.items()))}
        print('Verified images, dimensions and GT:', ds, n, flush=True)

    results = {}
    for label, entry in plan['audits'].items():
        audit = verified(reports/entry['report'], entry['sha256'])
        base = inference/label
        hashes = audit['sources']
        def read_saved(path, lines=False):
            return verified(path, hashes[str(path)]['sha256'], lines=lines)

        done = read_saved(base/'DONE.json')
        need(audit['status'] == 'saved_output_audit_complete' and audit['label'] == done['label'] == label and
             done['status'] == 'inference_complete' and
             done['contract_sha256'] == audit['contract_sha256'] == plan['contract_sha256'] and
             done['subject']['sha256'] == audit['recorded_subject_sha256'], 'wrong saved predictions')
        acc = {ds: {t: Counter() for t in TARGETS.values()} for ds in facts}
        seen = Counter()
        for slot in range(8):
            ids = {row['record_id'] for row in pages[slot::8]}
            layouts = by_key(read_saved(base/f'shard{slot}'/'layout.jsonl', True), lambda v: v['record_id'])
            need(layouts.keys() == ids, 'layout shard differs')
            recorded = {rid: {} for rid in ids}
            for row in read_saved(base/f'shard{slot}'/'crops.input.jsonl', True):
                key = row['record_id']
                rid, idx, task = key.rsplit('#', 2)
                need(rid in ids and idx.isdecimal() and task in TARGETS.values() and
                     key not in recorded[rid] and type(row['order']) is int, 'invalid submitted crop')
                recorded[rid][key] = row['order']
            for rid, layout in layouts.items():
                if rid not in truth:
                    continue
                ds = populations[rid]
                need(isinstance(layout['response'], str), 'missing layout response')
                preds = replay(rid, layout['response'], sizes[rid], recorded[rid], parser, cutter, crop['pad_pixels'])
                seen[ds] += 1
                for task, boxes in preds.items():
                    a = acc[ds][task]
                    gold = truth[rid][task]
                    a['targets'] += len(gold)
                    a['crops'] += len(boxes)
                    a['pages_with_targets'] += bool(gold)
                    matrix = iou(gold, boxes)
                    for thr in THRESHOLDS:
                        a[f'matched{int(thr*100)}'] += matches(matrix, thr)
        for ds, tasks in acc.items():
            need(seen[ds] == facts[ds]['pages'], 'did not score every target page')
            for typ, task in TARGETS.items():
                row = tasks[task]
                need(row['targets'] == facts[ds]['gt_counts']['eligible:'+typ] and
                     row['crops'] == audit['counts'][ds]['requested_crops_'+task] and
                     0 <= row['matched75'] <= row['matched50'] <= min(row['targets'], row['crops']),
                     'GT, crop or match counts disagree')
            tasks['all'] = {k: sum(row[k] for row in tasks.values())
                            for k in ('targets', 'crops', 'matched50', 'matched75')}
        results[label] = {'model_sha256': done['subject']['sha256'], 'datasets': acc}
        print('Verified and matched:', label, dict(seen), flush=True)
    return {'protocol': plan['protocol'], 'plan_sha256': digest(plan_bytes), 'datasets': facts, 'models': results}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'contract', 'runtime', 'inference', 'reports', 'out'):
        a.add_argument('--'+name, type=Path, required=True)
    args = a.parse_args()
    result = measure(args.plan, args.contract, args.runtime, args.inference, args.reports)
    # Exclusive publish: a failed reduction never leaves a plausible final JSON.
    temp = args.out.with_name('.'+args.out.name+'.'+str(os.getpid())+'.tmp')
    with temp.open('x') as out:
        json.dump(result, out, ensure_ascii=False, indent=2, sort_keys=True)
        out.write('\n')
    try:
        os.link(temp, args.out)
    finally:
        temp.unlink()


if __name__ == '__main__':
    main()
