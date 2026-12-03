"""Audit persisted requests, crops and page outputs without rerunning inference.

Run the full audit on a CPU worker with JFS. Crop counts describe the frozen
pipeline's requests, not the accuracy of its predicted boxes.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate JSON object key: ' + key)
        result[key] = value
    return result


def read(path, sources, jsonl=False):
    raw = path.read_bytes()
    sources[str(path)] = {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}
    if jsonl:
        return [json.loads(line, object_pairs_hook=unique_object) for line in raw.splitlines() if line.strip()]
    return json.loads(raw, object_pairs_hook=unique_object)


def indexed(rows, expected=None):
    result = {}
    for row in rows:
        key = row['record_id']
        if not isinstance(key, str) or not key or key in result:
            raise ValueError('missing or duplicate record identity')
        result[key] = row
    if expected is not None and set(result) != set(expected):
        raise ValueError('record population differs')
    return result


def check_completion(folder, manifest, contract_sha, sources):
    done = read(folder / 'DONE.json', sources)
    if (done.get('status') != 'inference_complete' or done.get('label') != folder.name
            or done.get('contract_sha256') != contract_sha):
        raise ValueError('inference completion identity differs')
    for stage in ('one_stage', 'two_stage'):
        if set(done['results'][stage]) != set(manifest['datasets']):
            raise ValueError('completion datasets differ')
        for name, result in done['results'][stage].items():
            if (result['setting_id'] != manifest['settings'][stage]['setting_id']
                    or result['pages'] != manifest['datasets'][name]['pages']):
                raise ValueError('completion setting or page count differs')
    return done


def audit(contract, reference, candidate, shards=8):
    if type(shards) is not int or shards < 1:
        raise ValueError('a positive shard count is required')
    sources = {}
    manifest = read(contract / 'MANIFEST.json', sources)
    population = read(contract / 'pages.jsonl', sources, jsonl=True)
    pages = indexed(population)
    if (manifest.get('status') != 'frozen' or len(pages) != manifest['total_pages']
            or sources[str(contract / 'pages.jsonl')]['sha256'] != manifest['population_sha256']):
        raise ValueError('frozen page population differs')
    datasets = collections.Counter(page['dataset'] for page in pages.values())
    if dict(datasets) != {name: value['pages'] for name, value in manifest['datasets'].items()}:
        raise ValueError('dataset page counts differ from frozen population')
    contract_sha = sources[str(contract / 'MANIFEST.json')]['sha256']
    check_completion(reference, manifest, contract_sha, sources)
    done = check_completion(candidate, manifest, contract_sha, sources)

    # These are the exact prediction bytes accepted by the completion record.
    final = {}
    for stage in ('one_stage', 'two_stage'):
        final[stage] = {}
        for dataset, result in done['results'][stage].items():
            path = candidate / dataset / (stage + '.jsonl')
            if Path(result['raw']) != path:
                raise ValueError('prediction path differs from completion record')
            rows = read(path, sources, jsonl=True)
            if sources[str(path)]['sha256'] != result['sha256']:
                raise ValueError('prediction bytes changed after completion')
            selected = [page for page in population if page['dataset'] == dataset]
            by_name = indexed(rows, [page['name'] for page in selected])
            if dict(collections.Counter(row['status'] for row in rows)) != result['status_counts']:
                raise ValueError('completion status counts differ')
            for page in selected:
                row = by_name[page['name']]
                if row['source_record_id'] != page['record_id'] or row['image_id'] != page['page_id']:
                    raise ValueError('prediction source page differs')
                final[stage][page['record_id']] = row

    counts = {dataset: collections.Counter({
        'requested_crops': 0, 'requested_crops_text': 0, 'requested_crops_formula': 0,
        'requested_crops_table': 0, 'nonempty_recognized_crops': 0, 'truncated_crops': 0,
    }) for dataset in datasets}
    for slot in range(shards):
        selected = population[slot::shards]
        expected = {page['record_id'] for page in selected}
        folder = candidate / f'shard{slot}'
        for task, prompt in (('direct', 'markdown'), ('layout', 'layout')):
            filename = task + '.input.jsonl'
            new = read(folder / filename, sources, jsonl=True)
            old = read(reference / f'shard{slot}' / filename, sources, jsonl=True)
            indexed(new, expected)
            frozen = [{'record_id': page['record_id'], 'images': [page['image']],
                       'messages': [{'role': 'user', 'content': '<image>' + manifest['prompts'][prompt]}]}
                      for page in selected]
            if new != old or new != frozen:
                raise ValueError('saved requests differ from baseline or frozen contract')
        direct = indexed(read(folder / 'direct.jsonl', sources, jsonl=True), expected)
        layout = indexed(read(folder / 'layout.jsonl', sources, jsonl=True), expected)
        assembled = indexed(read(folder / 'assembled.jsonl', sources, jsonl=True), expected)
        crops = indexed(read(folder / 'crops.input.jsonl', sources, jsonl=True))
        recognized = indexed(read(folder / 'recognized.jsonl', sources, jsonl=True), crops)
        crop_count, crop_tokens, truncated = (collections.Counter() for _ in range(3))
        block_keys = set()
        for key, row in crops.items():
            try:
                parent, block_index, task = key.rsplit('#', 2)
            except ValueError as exc:
                raise ValueError('invalid crop record identity') from exc
            if parent not in expected or not block_index.isdecimal() or task not in ('text', 'formula', 'table'):
                raise ValueError('crop does not belong to this page shard')
            block_key = (parent, int(block_index))
            if block_key in block_keys:
                raise ValueError('duplicate page block index')
            block_keys.add(block_key)
            images = row.get('images')
            if (not isinstance(images, list) or len(images) != 1
                    or not isinstance(images[0], str) or not images[0].strip()):
                raise ValueError('crop must have exactly one nonempty image reference')
            if row['messages'] != [{'role': 'user', 'content': '<image>' + manifest['prompts'][task]}]:
                raise ValueError('crop prompt differs from frozen contract')
            prediction = recognized[key]
            if (not isinstance(prediction['response'], str) or type(prediction['n_tokens']) is not int
                    or prediction['n_tokens'] < 0):
                raise ValueError('invalid crop response')
            crop_count[parent] += 1
            crop_tokens[parent] += prediction['n_tokens']
            truncated[parent] += int(prediction['finish_reason'] == 'length')
            counter = counts[pages[parent]['dataset']]
            counter['requested_crops'] += 1
            counter['requested_crops_' + task] += 1
            counter['nonempty_recognized_crops'] += int(bool(prediction['response'].strip()))
            counter['truncated_crops'] += int(prediction['finish_reason'] == 'length')
        for page in selected:
            key = page['record_id']
            one, two = final['one_stage'][key], final['two_stage'][key]
            raw_one, raw_layout, raw_two = direct[key], layout[key], assembled[key]
            if not all(isinstance(row['response'], str) for row in (raw_one, raw_layout, raw_two)):
                raise ValueError('invalid raw page response')
            for output, raw, is_truncated in (
                (one, raw_one, raw_one['finish_reason'] == 'length'),
                (two, raw_two, raw_layout['finish_reason'] == 'length' or truncated[key] > 0),
            ):
                status = 'truncated' if is_truncated else ('ok' if raw['response'].strip() else 'empty')
                if (output['response'] != raw['response'] or output['pred_markdown'] != raw['response']
                        or output['status'] != status):
                    raise ValueError('raw page response differs from completed prediction')
            if (two['layout_finish_reason'] != raw_layout['finish_reason']
                    or two['layout_tokens'] != raw_layout['n_tokens']
                    or two['crop_tokens'] != crop_tokens[key] or two['truncated_crops'] != truncated[key]):
                raise ValueError('two-stage crop or layout accounting differs')
            counter = counts[page['dataset']]
            counter['pages'] += 1
            counter['pages_with_requested_crops'] += int(crop_count[key] > 0)
            counter['nonempty_raw_layout'] += int(bool(raw_layout['response'].strip()))
            counter['layout_contains_bbox_literal'] += int('bbox' in raw_layout['response'].lower())
            counter['layout_exactly_equals_direct'] += int(raw_layout['response'] == raw_one['response'])
            counter['layout_truncated_pages'] += int(raw_layout['finish_reason'] == 'length')
            counter['nonempty_one_stage_pages'] += int(bool(one['pred_markdown'].strip()))
            counter['nonempty_two_stage_pages'] += int(bool(two['pred_markdown'].strip()))
            counter['one_stage_' + one['status']] += 1
            counter['two_stage_' + two['status']] += 1
    return {'status': 'saved_output_audit_complete', 'label': candidate.name,
            'reference_label': reference.name, 'contract_sha256': contract_sha,
            'recorded_subject_sha256': done['subject']['sha256'], 'counts': counts, 'sources': sources,
            'limits': [
                'Read-only diagnostic of saved outputs; no inference, parser or scoring changes.',
                'Requested crops are the frozen pipeline output, not a box-accuracy or recall score.',
                'Literal markers and exact string matches do not classify response semantics.',
                'Checkpoint identity is the recorded completion identity; weights are not rehashed here.',
                'Image references are checked; historical image bytes and crop provenance rely on the frozen execution.',
                'Intermediate hashes identify current snapshots; layout-to-crop and recognition-to-assembly content semantics are not recomputed.',
                'No ground-truth boxes, reference text, or page-image contents are read.',
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('contract', 'reference', 'candidate', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if not os.path.ismount('/mnt/wangbin02-jfs'):
        raise ValueError('run this audit on a worker with JFS')
    if args.out.exists():
        raise ValueError('audit output already exists; inspect before retrying')
    report = audit(args.contract, args.reference, args.candidate)
    with args.out.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({key: report[key] for key in ('status', 'label', 'counts')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
