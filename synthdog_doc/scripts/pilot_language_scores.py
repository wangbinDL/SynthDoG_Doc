"""Describe saved synthetic or real scores grouped by languages in the new synthetic pages."""
import argparse
import collections
import hashlib
import json
import math
import statistics
from pathlib import Path

METRICS = ('text_edit', 'formula_cdm', 'table_teds')


def read(path, pin):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(f'different evidence file: {path}')
    return json.loads(data)


def summarize(metrics, pages):
    values = {k: [v for page, v in metrics[k].items() if page in pages] for k in METRICS}
    means = {k: statistics.fmean(seq) if seq else None for k, seq in values.items()}
    overall = None
    if all(x is not None for x in means.values()):
        overall = 100 * (1 - means['text_edit'] + means['formula_cdm'] + means['table_teds']) / 3
    return {'pages': len(pages), 'metric_pages': {k: len(v) for k, v in values.items()},
            'means': means, 'overall': overall}


def real_languages(names, manifest_path, expected_sha):
    """Match the original real-document page IDs to the frozen scorer's image names."""
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('real document manifest changed')
    by_id = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key, lang = row['page_id'], row['lang']
        if (not isinstance(key, str) or not key or key in by_id
                or not isinstance(lang, str) or not lang):
            raise ValueError('invalid or duplicate real document metadata')
        by_id[key] = lang
    used, result = set(), {}
    for name in names:
        aliases = {name}
        image = Path(name)
        if image.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp', '.tif', '.tiff'):
            aliases.add(image.stem)
        matches = aliases & by_id.keys()
        if len(matches) != 1 or used.intersection(matches):
            raise ValueError('missing, reused or ambiguous real document identity')
        key = matches.pop()
        result[name] = by_id[key]
        used.add(key)
    if used != by_id.keys():
        raise ValueError('real document list and evaluation pages differ')
    return result


def evaluate(root, mix_path, plan, *, gt_copy=None, metric_cache=None):
    contract = read(root / 'eval_contract_v2_frozen.json', plan['frozen_contract_sha256'])
    mix = read(mix_path, plan['recipe_mix_sha256'])
    split = plan['split']
    if split not in ('synthetic', 'real'):
        raise ValueError('this analysis requires multilingual pages')
    config = contract['datasets'][split]
    population = {}
    for page in read(gt_copy if gt_copy is not None else config['gt'], config['gt_sha256']):
        info = page['page_info']
        key = Path(info['image_path']).name
        if not key or key in population:
            raise ValueError('duplicate or missing evaluation page')
        population[key] = info['page_attribute']['sdd_lang'] if split == 'synthetic' else None
    if split == 'real':
        population = real_languages(population, root / 'runtime_comparison_v1/real_document_manifest.jsonl',
                                    plan['real_manifest_sha256'])
    if any(not isinstance(x, str) or not x for x in population.values()):
        raise ValueError('missing page language')
    groups = collections.defaultdict(set)
    for page, lang in population.items():
        groups['in_common_recipe' if lang in mix['languages'] else 'nl_pl'].add(page)
    counts = collections.Counter(population.values())
    if (set(population.values()) - set(mix['languages']) != set(plan['outside_languages'])
            or len(population) != config['pages'] or {k: len(v) for k, v in groups.items()} != plan['groups']
            or (split == 'real' and {k: counts[k] for k in plan['outside_languages']}
                != plan['outside_language_pages'])):
        raise ValueError('evaluated population differs from the fixed subgroup definition')
    results, metric_keys, rulers, evidence = {}, {}, set(), {}
    for label, pin in plan['score_receipts'].items():
        receipt = read(root / 'eval' / label / f'scores-{split}.verified.json', pin)
        if (receipt['status'] != 'verified' or receipt['label'] != label or receipt['dataset'] != plan['split']
                or receipt['results'].keys() != {'one_stage', 'two_stage'}):
            raise ValueError('wrong subject or scoring receipt')
        results[label] = {}
        for stage, score in receipt['results'].items():
            if (score['status'] != 'verified' or score['name'] != stage or score['gt_sha256'] != config['gt_sha256']
                    or score['pages'] != len(population) or score['setting_id'] != contract['settings'][stage]['setting_id']):
                raise ValueError('inference settings or ground truth differ')
            rulers.add(score['ruler_id'])
            digest = score['page_metrics_sha256']
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ValueError('invalid per-page evidence digest')
            metrics = read(metric_cache / digest if metric_cache is not None else score['page_metrics'], digest)
            evidence[label + '/' + stage] = score['page_metrics_sha256']
            for key in METRICS:
                values = metrics[key]
                if (not values.keys() <= population.keys() or set(values) != metric_keys.setdefault(key, set(values))
                        or any(type(v) not in (float, int) or not math.isfinite(v) for v in values.values())):
                    raise ValueError(f'different or invalid metric population: {key}')
            full = summarize(metrics, population)
            if (full['metric_pages'] != score['metric_page_counts']
                    or not math.isclose(full['overall'], score['overall'], rel_tol=0, abs_tol=1e-9)
                    or any(not math.isclose(full['means'][k], score[k], rel_tol=0, abs_tol=1e-9) for k in METRICS)):
                raise ValueError('full-population reconstruction differs from the published score')
            strata = {k: summarize(metrics, pages) for k, pages in groups.items()}
            if any(sum(v['metric_pages'][k] for v in strata.values()) != full['metric_pages'][k] for k in METRICS):
                raise ValueError('subgroup metric counts do not reconcile')
            results[label][stage] = {**strata, 'full': full, 'full_healthy': score['healthy']}
    if len(rulers) != 1:
        raise ValueError('different evaluation rules across subjects')
    return {'results': results, 'ruler_id': rulers.pop(), 'page_metrics_sha256': evidence,
            'languages_outside_common_recipe': plan['outside_languages'], 'scope': plan['scope']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('root', 'mix', 'plan', 'out'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--gt-copy', type=Path, help='Use another byte-identical copy of the frozen GT.')
    parser.add_argument('--metric-cache', type=Path, help='Read per-page scores by SHA-256 from this directory.')
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    result = evaluate(args.root, args.mix, json.loads(plan_bytes),
                      gt_copy=args.gt_copy, metric_cache=args.metric_cache)
    result.update(plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with args.out.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
