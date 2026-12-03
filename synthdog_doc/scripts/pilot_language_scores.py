"""Describe saved synthetic scores inside/outside the common synthetic recipe's language list."""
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


def evaluate(root, mix_path, plan):
    contract = read(root / 'eval_contract_v2_frozen.json', plan['frozen_contract_sha256'])
    mix = read(mix_path, plan['recipe_mix_sha256'])
    config = contract['datasets'][plan['split']]
    population, groups = {}, collections.defaultdict(set)
    for page in read(config['gt'], config['gt_sha256']):
        info = page['page_info']
        key, lang = Path(info['image_path']).name, info['page_attribute']['sdd_lang']
        if key in population or not lang:
            raise ValueError('ambiguous language metadata for the evaluated pages')
        population[key] = lang
        groups['in_common_recipe' if lang in mix['languages'] else 'nl_pl'].add(key)
    if (set(population.values()) - set(mix['languages']) != set(plan['outside_languages'])
            or len(population) != config['pages'] or {k: len(v) for k, v in groups.items()} != plan['groups']):
        raise ValueError('evaluated population differs from the fixed subgroup definition')
    results, metric_keys, rulers, evidence = {}, {}, set(), {}
    for label, pin in plan['score_receipts'].items():
        receipt = read(root / 'eval' / label / 'scores-synthetic.verified.json', pin)
        if (receipt['status'] != 'verified' or receipt['label'] != label or receipt['dataset'] != plan['split']
                or receipt['results'].keys() != {'one_stage', 'two_stage'}):
            raise ValueError('wrong subject or scoring receipt')
        results[label] = {}
        for stage, score in receipt['results'].items():
            if (score['status'] != 'verified' or score['name'] != stage or score['gt_sha256'] != config['gt_sha256']
                    or score['pages'] != len(population) or score['setting_id'] != contract['settings'][stage]['setting_id']):
                raise ValueError('inference settings or ground truth differ')
            rulers.add(score['ruler_id'])
            metrics = read(score['page_metrics'], score['page_metrics_sha256'])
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
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    result = evaluate(args.root, args.mix, json.loads(plan_bytes))
    result.update(plan_sha256=hashlib.sha256(plan_bytes).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with args.out.open('x') as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write('\n')
