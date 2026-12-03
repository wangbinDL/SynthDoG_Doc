"""An apparent tie (including two zeros) does not prove a paired analysis was published."""
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_hourly_pairs import ARMS, SPLITS, STAGES, add_recipe_comparisons, audit_scores  # noqa: E402
from pilot_hourly_report import make_report, render  # noqa: E402

NOW = dt.datetime(2026, 12, 3, tzinfo=dt.timezone.utc)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value).encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def state(tmp_path):
    root = tmp_path / 'run'
    pilot = {'schema_version': 2, 'updated_at': NOW.isoformat(), 'runs': [], 'cross_arm_comparisons': []}
    live = tmp_path / 'portal/benchmark.html'
    live.parent.mkdir()
    live.write_text('page observed by publisher')
    pins = {}
    publication = {'status': 'published_verified', 'http_status': 200, 'at': NOW.isoformat(),
                   'html_sha256': hashlib.sha256(live.read_bytes()).hexdigest(), 'receipts': pins}
    subjects = {arm: {'sha256': hashlib.sha256(arm.encode()).hexdigest()} for _, arm in ARMS.values()}
    for name, arm in ARMS.values():
        stages = {s: {'results': {}} for s in STAGES}
        pilot['runs'].append({'arm': name, 'stages': stages})
        for split, (ds, n) in SPLITS.items():
            path = root / 'eval' / arm / f'scores-{ds}.verified.json'
            results = {s: {'status': 'verified', 'pages': n, 'stage': s, 'overall': 0.0, 'healthy': True, 'setting_id': s,
                           'ruler_id': 'ruler', 'gt_sha256': ds, 'dataset_sha256': split,
                           'subject': subjects[arm]} for s in STAGES}
            pins[str(path)] = put(path, {'status': 'verified', 'dataset': ds, 'label': arm, 'results': results})
            for s in STAGES:
                stages[s]['results'][split] = {**results[s], 'checkpoint_sha256': subjects[arm]['sha256'],
                                               'receipt_sha256': pins[str(path)]}
    actions = {}

    def release(candidate='C', reference='B'):
        ca, re = ARMS[candidate][1], ARMS[reference][1]
        folder = root / 'comparisons' / f'{ca}_minus_{re}'
        path = folder / 'VERIFIED.json'
        actions[f'cross_{candidate.lower()}_minus_{reference.lower()}'] = {'completion': str(path)}
        upstream = {'status': 'cross_arm_released', 'candidate': ca, 'reference': re, 'subjects': subjects,
                    'sources': dict(pins)}
        pin = pins[str(folder / 'release.json')] = put(folder / 'release.json', upstream)
        items = {}
        for s in STAGES:
            cells = {}
            for key, (ds, _) in SPLITS.items():
                cell = {'status': 'comparison_verified', 'overall_delta': 0.0, 'ci95': None,
                        'normal_pages': 0, 'normal_delta': None}
                pair = {'status': 'comparison_verified', 'dataset': ds, 'comparison_kind': 'model_at_fixed_stage',
                        'overall_delta': 0.0, 'bootstrap': {'ci95': None},
                        'both_finished_nonempty': {'pages': 0, 'overall_delta': None}}
                for role, arm in [('candidate', ca), ('reference', re)]:
                    pin_side = pins[str(root / 'eval' / arm / f'scores-{ds}.verified.json')]
                    cell[role + '_receipt_sha256'] = pin_side
                    pair[role] = {'stage': s, 'subject': subjects[arm], 'overall': 0.0, 'report_sha256': pin_side}
                items[ds + '/' + s] = {'result': pair}
                cells[key] = cell
            pilot['cross_arm_comparisons'].append({'candidate': ARMS[candidate][0], 'reference': ARMS[reference][0],
                                                   'stage': s, 'results': cells})
        pins[str(path)] = put(path, {'status': 'cross_arm_comparisons_verified', 'candidate': ca, 'reference': re,
                                     'release_sha256': pin, 'results': items})

    def run():
        put(root / 'portal_pilot_latest.json', publication)
        snapshot = {'observed_at': NOW.isoformat(), 'tasks': {}}
        audit = audit_scores(root, pilot, NOW.isoformat())
        report = make_report(snapshot, pilot, {}, NOW, score_audit=audit)
        add_recipe_comparisons(root, report, pilot, actions, audit)
        return report
    return root, pilot, publication, release, run


def test_two_sets_of_six_scores_are_not_a_paired_analysis(state):
    _, _, _, _, run = state
    report = run()
    assert report['verified_finetuned_scores'] == 18 and report['verified_recipe_comparisons'] == 0
    pending = [r for r in report['remaining'] if '配对比较' in r[0]]
    assert len(pending) == 3 and all('两组各有六项分数' in r[1] for r in pending)


def test_publish_c_minus_b_only_and_keep_a_pairs_visible_in_both_formats(state):
    _, pilot, _, release, run = state
    pilot['runs'][0]['stages'] = {}
    release()
    report = run()
    assert report['verified_finetuned_scores'] == 12 and report['verified_recipe_comparisons'] == 6
    assert set(report['recipe_comparison_evidence']) == {'C-B'}
    for body in render(report):
        done, rest = body.split('进行中', 1)
        assert '12 / 18' in done and '6 / 18' in done and 'C − B 配对比较' in done
        assert 'A − B 配对比较' in rest and 'A − C 配对比较' in rest


def test_hourly_numbers_keep_order_missing_zero_and_fallback_in_both_formats(state):
    root, pilot, publication, _, run = state
    pilot['runs'][0]['stages'] = {}
    # A nonzero in only the second prediction on the real set exposes swapped axes.
    path = root / 'eval/arm-c-v2/scores-real.verified.json'
    raw = json.loads(path.read_bytes())
    raw['results']['two_stage'].update(overall=82.756996, healthy=False)
    pin = publication['receipts'][str(path)] = put(path, raw)
    for stage in STAGES:
        pilot['runs'][2]['stages'][stage]['results']['real1883'].update(
            raw['results'][stage], receipt_sha256=pin)
    for body in render(run()):
        assert '整页直出 / 预测布局后逐块识别' in body
        assert '原模型 — / —；A — / —；B 0.00 / 0.00；C 0.00 / 82.76†' in body
        assert body.count('82.76†') == 1
        assert '多语言真实（1,883 页）' in body
    # A string/number/truthy flag or a mismatched boolean cannot remove the dagger.
    for flag in (True, 0, None, 'false'):
        pilot['runs'][2]['stages']['two_stage']['results']['real1883']['healthy'] = flag
        report = run()
        assert report['verified_finetuned_scores'] == 11
        assert 'C 0.00 / —' in dict(report['score_rows'])['多语言真实（1,883 页）']
        assert all('82.76' not in body for body in render(report))


@pytest.mark.parametrize('issue', ['duplicate_stage', 'wrong_direction', 'missing_cell', 'wrong_checkpoint', 'stale_pin',
                                    'changed_score_file', 'different_publication', 'different_html', 'future',
                                    'null_results', 'malformed_score', 'duplicate_model', 'wrong_stage', 'null_stages'])
def test_reject_incomplete_stale_or_misassigned_comparison_without_crashing(state, issue):
    root, pilot, pub, release, run = state
    release()
    first = pilot['cross_arm_comparisons'][0]
    s = pilot['runs'][2]['stages']['one_stage']['results']
    if issue == 'duplicate_stage':
        pilot['cross_arm_comparisons'].append(first)
    elif issue == 'wrong_direction':
        first['candidate'], first['reference'] = first['reference'], first['candidate']
    elif issue == 'missing_cell':
        del first['results']['official1651']
    elif issue == 'wrong_checkpoint':  # All displayed scores are exactly zero.
        s['official1651']['checkpoint_sha256'] = 'different training'
    elif issue == 'stale_pin':
        first['results']['official1651']['reference_receipt_sha256'] = 'different publication'
    elif issue == 'changed_score_file':
        path = root / 'eval/arm-b-v2/scores-real.verified.json'
        path.write_bytes(path.read_bytes() + b' ')
    elif issue == 'different_publication':
        pilot['updated_at'] = (NOW - dt.timedelta(hours=1)).isoformat()
    elif issue == 'different_html':
        (root.parent / 'portal/benchmark.html').write_text('unpublished snapshot')
    elif issue == 'future':
        pub['at'] = pilot['updated_at'] = (NOW + dt.timedelta(seconds=1)).isoformat()
    elif issue == 'null_results':
        first['results'] = None
    elif issue == 'malformed_score':
        s['official1651'] = []
    elif issue == 'duplicate_model':
        pilot['runs'].append(pilot['runs'][2])
    elif issue == 'wrong_stage':
        s['official1651']['stage'] = 'two_stage'
    elif issue == 'null_stages':
        pilot['runs'][2]['stages'] = None
    report = run()
    assert report['verified_recipe_comparisons'] == 0
    assert sum('配对比较' in r[0] for r in report['remaining']) == 3
    expected = {'wrong_checkpoint': 17, 'changed_score_file': 16, 'different_publication': 0,
                'different_html': 0, 'future': 0, 'malformed_score': 17, 'duplicate_model': 12,
                'wrong_stage': 17, 'null_stages': 12}
    assert report['verified_finetuned_scores'] == expected.get(issue, 18)


def test_one_damaged_pair_does_not_hide_the_other_two_or_add_a_reference_model(state):
    _, pilot, _, release, run = state
    for ca, re in [('C', 'B'), ('A', 'B'), ('A', 'C')]:
        release(ca, re)
    pilot['runs'].extend([None, {'arm': 'external', 'stages': pilot['runs'][0]['stages']}])
    pilot['cross_arm_comparisons'].append(None)
    assert run()['verified_recipe_comparisons'] == 18
    pilot['cross_arm_comparisons'][0]['results'] = []
    report = run()
    assert report['verified_finetuned_scores'] == 18
    assert report['verified_recipe_comparisons'] == 12
    assert set(report['recipe_comparison_evidence']) == {'A-B', 'A-C'}


@pytest.mark.parametrize('issue', ['deep_receipt', 'extreme_delta'])
def test_malformed_pinned_comparison_leaves_six_scores_per_model_intact(state, issue):
    root, pilot, pub, release, run = state
    release()
    path = root / 'comparisons/arm-c-v2_minus_arm-b-v2/VERIFIED.json'
    if issue == 'deep_receipt':
        raw = b'[' * 2500 + b'0' + b']' * 2500
        path.write_bytes(raw)
        pub['receipts'][str(path)] = hashlib.sha256(raw).hexdigest()
    else:
        invalid = 10 ** 400
        saved = json.loads(path.read_bytes())
        saved['results']['official/one_stage']['result']['overall_delta'] = invalid
        pub['receipts'][str(path)] = put(path, saved)
        pilot['cross_arm_comparisons'][0]['results']['official1651']['overall_delta'] = invalid
    report = run()
    assert report['verified_finetuned_scores'] == 18 and report['verified_recipe_comparisons'] == 0
