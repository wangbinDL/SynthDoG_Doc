"""Count the inputs and generated tokens behind the two scored prediction paths.

Reads saved predictions; does not load a model, images or reference answers.
The counts cover the predictions used for scoring, not discarded attempts,
input tokens, batch latency, or GPU time.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def rows(path, hashes):
    """Hash the exact bytes being reduced; refuse blank/invalid JSONL records."""
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            h.update(line)
            yield json.loads(line)
    hashes[str(path)] = h.hexdigest()


def nonnegative(row, field):
    n = row[field]
    require(type(n) is int and n >= 0, f'invalid {field}')
    return n


def audit(contract, predictions, receipts):
    manifest_bytes = (contract / 'MANIFEST.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    done_bytes = (predictions / 'DONE.json').read_bytes()
    done = json.loads(done_bytes)
    run = json.loads((predictions / 'RUN.json').read_bytes())
    label = predictions.name
    require(manifest['status'] == 'frozen' and done['status'] == 'inference_complete' and
            done['label'] == run['label'] == receipts.name == label and
            done['subject'] == run['subject'] and digest(manifest_bytes) ==
            done['contract_sha256'] == run['contract_sha256'] and
            (receipts / 'DONE.json').read_bytes() == done_bytes, 'unbound prediction run')
    hashes = {}
    pages = list(rows(contract / 'pages.jsonl', hashes))
    require(hashes[str(contract / 'pages.jsonl')] == manifest['population_sha256'] and
            len(pages) == manifest['total_pages'], 'page population differs')
    population = {p['record_id']: p for p in pages}
    require(len(population) == len(pages), 'duplicate source page')
    splits = manifest['datasets']
    stages = ('one_stage', 'two_stage')
    require(set(done['results']) == set(stages) and
            all(set(done['results'][stage]) == set(splits) for stage in stages), 'missing scored split')
    result, expected_crops, expected_layouts, score_hashes = {}, {}, {}, {}
    for split, source in splits.items():
        group = {p['name']: p for p in pages if p['dataset'] == split}
        require(len(group) == sum(p['dataset'] == split for p in pages) and group, 'invalid page names')
        score_bytes = (receipts / f'scores-{split}.verified.json').read_bytes()
        batch = json.loads(score_bytes)
        require(batch['status'] == 'verified' and batch['label'] == label and batch['dataset'] == split and
                set(batch['results']) == set(stages), 'wrong scoring receipt')
        score_hashes[split] = digest(score_bytes)
        totals = result[split] = {'pages': len(group), 'direct_output_tokens': 0, 'layout_output_tokens': 0,
                                  'crop_output_tokens': 0, 'crop_inputs': 0, 'nonempty_two_stage_pages': 0}
        for stage in stages:
            accepted = done['results'][stage][split]
            score = batch['results'][stage]
            path = predictions / split / (stage + '.jsonl')
            require(Path(accepted['raw']) == path and score['status'] == 'verified' and
                    score['subject'] == done['subject'] and score['gt_sha256'] == source['gt_sha256'] and
                    score['stage'] == stage and score['setting_id'] == accepted['setting_id'] ==
                    manifest['settings'][stage]['setting_id'], 'score or generation identity changed')
            seen, states = set(), Counter()
            for row in rows(path, hashes):
                name = row['record_id']
                require(name in group and name not in seen, 'unknown or duplicate final page')
                p = group[name]
                rid = p['record_id']
                require(row['source_record_id'] == rid and row['image_id'] == p['page_id'], 'page identity differs')
                seen.add(name)
                states[row['status']] += 1
                if stage == 'one_stage':
                    totals['direct_output_tokens'] += nonnegative(row, 'n_tokens')
                else:
                    expected_layouts[rid] = nonnegative(row, 'layout_tokens')
                    expected_crops[rid] = nonnegative(row, 'crop_tokens')
                    totals['layout_output_tokens'] += expected_layouts[rid]
                    totals['crop_output_tokens'] += expected_crops[rid]
                    totals['nonempty_two_stage_pages'] += int(bool(row['pred_markdown'].strip()))
            require(seen == group.keys() and len(seen) == score['pages'] == accepted['pages'] and
                    states == score['prediction_status_counts'] == accepted['status_counts'] and
                    hashes[str(path)] == score['prediction_sha256'] == accepted['sha256'], 'final predictions differ')
    require(expected_layouts.keys() == expected_crops.keys() == population.keys(), 'missing completed page')
    shard_count = len(run['gpus'])
    require(shard_count == 8, 'unexpected inference topology')
    for slot in range(shard_count):
        shard = predictions / f'shard{slot}'
        parents = {p['record_id'] for p in pages[slot::shard_count]}
        layouts, inputs, got = set(), set(), set()
        for row in rows(shard / 'layout.jsonl', hashes):
            key = row['record_id']
            require(key in parents and key not in layouts and nonnegative(row, 'n_tokens') == expected_layouts[key],
                    'layout count or page differs from completed prediction')
            layouts.add(key)
        require(layouts == parents, 'missing layout input')
        for row in rows(shard / 'crops.input.jsonl', hashes):
            key = row['record_id']
            parent, index, task = key.rsplit('#', 2)
            require(parent in parents and index.isdecimal() and task in ('text', 'formula', 'table') and
                    key not in inputs, 'invalid or duplicate crop input')
            inputs.add(key)
            result[population[parent]['dataset']]['crop_inputs'] += 1
        observed_tokens = Counter()
        for row in rows(shard / 'recognized.jsonl', hashes):
            key = row['record_id']
            require(key in inputs and key not in got, 'unrequested or duplicate crop output')
            observed_tokens[key.rsplit('#', 2)[0]] += nonnegative(row, 'n_tokens')
            got.add(key)
        require(inputs == got and all(observed_tokens[k] == expected_crops[k] for k in parents),
                'crop population or per-page token sum differs from scored output')
    return {'label': label, 'subject_sha256': done['subject']['sha256'], 'contract_sha256': digest(manifest_bytes),
            'done_sha256': digest(done_bytes), 'score_receipts': score_hashes, 'counts': result, 'sources': hashes}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for option in ('contract', 'predictions', 'receipts', 'out'):
        ap.add_argument('--' + option, type=Path, required=True)
    args = ap.parse_args()
    report = audit(args.contract, args.predictions, args.receipts)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')


if __name__ == '__main__':
    main()
