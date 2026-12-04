"""Read published comparisons for the hourly report. No job submission or scoring."""
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

ARMS = {'A': ('A_real_synth', 'arm-a-v2'), 'B': ('B_synth', 'arm-b-v2'), 'C': ('C_synth_elements', 'arm-c-v2')}
PAIRS = (('C', 'B'), ('A', 'B'), ('A', 'C'))
SPLITS = {'official1651': ('official', 1651), 'synthetic1980': ('synthetic', 1980), 'real1883': ('real', 1883)}
STAGES = ('one_stage', 'two_stage')
IDENTITY = ('ruler_id', 'setting_id', 'dataset_sha256', 'gt_sha256')
INVALID = (OSError, KeyError, TypeError, ValueError, AttributeError, RecursionError, OverflowError)


def require(ok):
    if not ok:
        raise ValueError('comparison and publication disagree')


def as_dict(value):
    return value if isinstance(value, dict) else {}


def dict_rows(value):
    return [r for r in value if isinstance(r, dict)] if isinstance(value, list) else []


def stage_scores(stages):
    """Count only the named stage, population and verified result; zero is a real score."""
    cells = {}
    for stage in STAGES:
        results = as_dict(as_dict(as_dict(stages).get(stage)).get('results'))
        for key, (_, n) in SPLITS.items():
            s = as_dict(results.get(key))
            if (s.get('status') == 'verified' and s.get('stage') == stage and s.get('pages') == n
                    and type(s.get('overall')) in (int, float) and 0 <= s['overall'] <= 100
                    and all(isinstance(s.get(k), str) and s[k] for k in (*IDENTITY, 'checkpoint_sha256', 'receipt_sha256'))):
                cells[stage, key] = s
    return cells


def recipe_scores(pilot):
    runs = dict_rows(pilot.get('runs'))
    scores = {}
    for arm, (name, _) in ARMS.items():
        own = [r for r in runs if r.get('arm') == name]
        scores[arm] = stage_scores(own[0].get('stages')) if len(own) == 1 else {}
    return scores


def published_pins(root, pilot, generated):
    publication = json.loads((root / 'portal_pilot_latest.json').read_bytes())
    stamp = dt.datetime.fromisoformat(publication['at'])
    require(publication['status'] == 'published_verified' and publication['http_status'] == 200
            and publication['at'] == pilot.get('updated_at') and stamp.utcoffset() is not None
            and stamp <= dt.datetime.fromisoformat(generated)
            and hashlib.sha256((root.parent / 'portal/benchmark.html').read_bytes()).hexdigest() == publication['html_sha256'])
    return as_dict(publication['receipts'])


def pinned(path, pins):
    # Only open a path which was explicitly attested by this publication.
    digest = pins[str(path)]
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest)
    return json.loads(raw)


def audit_scores(root, pilot, generated):
    """Match the current public score cells to the exact bytes the HTTP publisher used."""
    if pilot.get('schema_version') != 2:
        return None
    try:
        pins = published_pins(root, pilot, generated)
    except INVALID:
        pins = {}
    projected = {'original': stage_scores(pilot.get('baselines')), **recipe_scores(pilot)}
    verified = {letter: {} for letter in projected}
    for letter, cells in projected.items():
        arm = 'original-v2' if letter == 'original' else ARMS[letter][1]
        for split, (ds, _) in SPLITS.items():
            if not any((s, split) in cells for s in STAGES):
                continue
            path = root / 'eval' / arm / f'scores-{ds}.verified.json'
            try:
                batch = pinned(path, pins)
                require(batch['status'] == 'verified' and batch['label'] == arm and batch['dataset'] == ds)
            except INVALID:
                continue
            for stage in STAGES:
                try:
                    public, saved = cells[stage, split], batch['results'][stage]
                    require(public['receipt_sha256'] == pins[str(path)]
                            and public['checkpoint_sha256'] == saved['subject']['sha256']
                            and type(saved['overall']) in (int, float)
                            and type(saved['healthy']) is bool and public['healthy'] is saved['healthy']
                            and all(public[k] == saved[k] for k in (*IDENTITY, 'status', 'stage', 'pages', 'overall')))
                except INVALID:
                    continue
                verified[letter][stage, split] = {**public, 'subject': saved['subject']}
    return {'scores': verified, 'pins': pins, 'unconfirmed': sum(len(projected[k]) - len(v) for k, v in verified.items())}


def verify_pair(root, actions, pins, rows, letters, scores):
    candidate, reference = letters
    target, source = ARMS[candidate][1], ARMS[reference][1]
    task = f'cross_{candidate.lower()}_minus_{reference.lower()}'
    aggregate = Path(actions[task]['completion'])
    require(aggregate.is_relative_to(root) and aggregate.name == 'VERIFIED.json'
            and aggregate.parent.name == f'{target}_minus_{source}')
    release = aggregate.with_name('release.json')
    evidence, upstream = pinned(aggregate, pins), pinned(release, pins)
    require(evidence['status'] == 'cross_arm_comparisons_verified' and upstream['status'] == 'cross_arm_released'
            and all((x['candidate'], x['reference']) == (target, source) for x in (evidence, upstream))
            and evidence['release_sha256'] == pins[str(release)])
    require(len(rows) == 2 and {r['stage'] for r in rows} == set(STAGES)
            and set(evidence['results']) == {ds + '/' + s for ds, _ in SPLITS.values() for s in STAGES})
    for row in rows:
        stage = row['stage']
        require(set(row['results']) == set(SPLITS))
        for split, (ds, _) in SPLITS.items():
            cell = row['results'][split]
            pair = evidence['results'][ds + '/' + stage]['result']
            require(pair['status'] == cell['status'] == 'comparison_verified' and pair['dataset'] == ds
                    and pair['comparison_kind'] == 'model_at_fixed_stage')
            a, b = (scores[arm][stage, split] for arm in letters)
            require(all(a[k] == b[k] for k in IDENTITY))
            for role, arm, score in [('candidate', target, a), ('reference', source, b)]:
                side = pair[role]
                path = root / 'eval' / arm / f'scores-{ds}.verified.json'
                require(score['subject'] == side['subject'] == upstream['subjects'][arm]
                        and side['stage'] == stage and side['overall'] == score['overall']
                        and side['report_sha256'] == score['receipt_sha256'] == cell[role + '_receipt_sha256']
                        == upstream['sources'][str(path)] == pins[str(path)])
            require(type(cell['overall_delta']) in (int, float) and -100 <= cell['overall_delta'] <= 100
                    and pair['overall_delta'] == cell['overall_delta']
                    and math.isclose(a['overall'] - b['overall'], cell['overall_delta'], rel_tol=0, abs_tol=1e-9)
                    and cell['ci95'] == pair['bootstrap']['ci95']
                    and cell['normal_pages'] == pair['both_finished_nonempty']['pages']
                    and cell['normal_delta'] == pair['both_finished_nonempty']['overall_delta'])
    return {'comparison_sha256': pins[str(aggregate)], 'release_sha256': pins[str(release)]}


def add_recipe_comparisons(root, report, pilot, actions, audit):
    if audit is None:
        return  # Historical layouts had no cross-recipe comparisons.
    scores, pins = audit['scores'], audit['pins']
    if not pins or audit['unconfirmed']:
        report['notes'].append('本次只计可与线上评测页和原始评分记录核对的成绩；未核对的项目保留待查，不表示原成绩为零。')
    checked = {}
    for candidate, reference in PAIRS:
        title = f'{candidate} − {reference} 配对比较'
        rows = [r for r in dict_rows(pilot.get('cross_arm_comparisons'))
                if (r.get('candidate'), r.get('reference')) == (ARMS[candidate][0], ARMS[reference][0])]
        if rows:
            try:
                receipt = verify_pair(root, actions, pins, rows, (candidate, reference), scores)
            except INVALID:
                reason = '已有比较记录；与两组评分或发布记录尚未核对一致'
            else:
                checked[f'{candidate}-{reference}'] = receipt
                report['completed'].append([title, '6 / 6 项已核验发布（三个评测集 × 两种预测）'])
                continue
        elif all(len(scores[letter]) == 6 for letter in (candidate, reference)):
            reason = '两组各有六项分数；等待按同一批页面比较'
        else:
            reason = '等待两组的最终模型验收和各自六项评分'
        report['remaining'].append([title, '6 项待核验；' + reason, '比较及核验耗时另计'])
    report['verified_recipe_comparisons'] = 6 * len(checked)
    report['recipe_comparison_evidence'] = checked
