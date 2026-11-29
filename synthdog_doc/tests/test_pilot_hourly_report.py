"""Progress summaries must not invent an ETA or turn saved steps into acceptance."""
import datetime as dt
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_hourly_report import make_report, publish, render, speed_window  # noqa: E402

NOW = dt.datetime(2026, 11, 29, 14, 0, tzinfo=dt.timezone.utc)


def log(last=50, *, jump=False, bad=False):
    rows = []
    for step in range(last - 20, last + 1):
        elapsed = step * 30
        if jump and step == last - 10:
            elapsed = 1
        rows.append(str({'loss': 'nan' if bad and step == last else '0.2',
                         'grad_norm': '1', 'global_step/max_steps': f'{step}/7817',
                         'elapsed_time': f'{elapsed}s'}))
    return {'text': '\n'.join(rows), 'mtime': NOW.timestamp()}


def snapshot(phase='Running', age=0):
    return {'observed_at': (NOW - dt.timedelta(seconds=age)).isoformat(), 'tasks': {
        'train_arm_c': {'platform': {'phase': phase}, 'training_steps': [50, 7817]}}}


def test_rate_uses_observed_step_not_newer_log_lines():
    value = speed_window(log(51), [50, 7817], NOW)
    assert value is None  # The available window lacks step 30; do not silently use 31–51.
    value = speed_window(log(), [50, 7817], NOW)
    assert value['seconds_per_step'] == 30
    assert value['remaining_compute_seconds'] == 7767 * 30


@pytest.mark.parametrize('kind', ['old', 'reset', 'nonfinite', 'missing'])
def test_unreliable_window_has_no_eta(kind):
    value = log(jump=kind == 'reset', bad=kind == 'nonfinite')
    if kind == 'old':
        value['mtime'] -= 301
    if kind == 'missing':
        value['text'] = value['text'].split('\n', 1)[1]
    assert speed_window(value, [50, 7817], NOW) is None


@pytest.mark.parametrize('phase,age', [('Pending', 0), ('Failed', 0), ('Running', 301)])
def test_queue_failure_or_stale_watch_never_gets_compute_eta(phase, age):
    report = make_report(snapshot(phase, age), {}, {'c': log()}, NOW)
    assert report['rate_windows'] == {}
    assert all('剩余计算' not in row[2] for row in report['running'])


def test_acceptance_requires_both_successful_terminal_states():
    s = snapshot()
    s['tasks']['train_arm_b'] = {'platform': {'phase': 'Succeeded'}, 'client_exit': '0',
                                'training_steps': [798, 798], 'run_dir': '/run-b', 'rjob': 'job-b'}
    s['tasks']['accept_arm_b'] = {'artifact_status': 'training_accepted', 'client_exit': '0',
                                 'business_exit': '0', 'platform': {'phase': 'Running'}}
    report = make_report(s, {}, {}, NOW)
    assert not any(row[0].startswith('B：') for row in report['completed'])
    s['tasks']['accept_arm_b']['platform']['phase'] = 'Succeeded'
    report = make_report(s, {}, {}, NOW)
    assert not any(row[0].startswith('B：') for row in report['completed'])
    receipt = {'b': {'status': 'training_accepted', 'arm': 'B_synth', 'run_dir': '/run-b',
                     'terminal_record': {'rjob': 'job-b'}}}
    report = make_report(s, {}, {}, NOW, receipt)
    assert any(row[0].startswith('B：') for row in report['completed'])
    s['tasks']['train_arm_b_retry1'] = {**s['tasks']['train_arm_b'], 'rjob': 'job-b-new'}
    report = make_report(s, {}, {}, NOW, receipt)
    assert not any(row[0].startswith('B：') for row in report['completed'])
    s['tasks'].pop('train_arm_b_retry1')
    s['tasks']['train_arm_b']['business_exit'] = '1'
    report = make_report(s, {}, {}, NOW, receipt)
    assert not any(row[0].startswith('B：') for row in report['completed'])


@pytest.mark.parametrize('task,phase', [('train_arm_c', 'Failed'), ('accept_arm_c', 'Failed'),
                                      ('eval_arm_c', 'Pending'), ('eval_arm_c', 'Running')])
def test_old_six_scores_never_hide_latest_task_state(task, phase):
    s = snapshot()
    s['tasks'][task] = {'platform': {'phase': phase}}
    pilot = {'runs': [{'arm': 'C_synth_elements', 'stages': {
        stage: {'results': {key: {'status': 'verified'} for key in ('official', 'real', 'synthetic')}}
        for stage in ('one', 'two')}}]}
    report = make_report(s, pilot, {}, NOW)
    assert any(row[0].startswith('C：') for row in report['running'])


def test_pending_new_training_does_not_display_old_inference_completion():
    s = snapshot()
    s['tasks'].update({
        'train_arm_c_retry1': {'platform': {'phase': 'Pending'}, 'rjob': 'new', 'run_dir': '/new'},
        'accept_arm_c': {'platform': {'phase': 'Succeeded'}, 'artifact_status': 'training_accepted',
                        'business_exit': '0', 'client_exit': '0'},
        'eval_arm_c': {'platform': {'phase': 'Succeeded'}, 'artifact_status': 'inference_complete',
                      'business_exit': '0', 'client_exit': '0'},
    })
    pilot = {'runs': [{'arm': 'C_synth_elements', 'stages': {
        stage: {'results': {key: {'status': 'verified'} for key in ('official', 'real', 'synthetic')}}
        for stage in ('one', 'two')}}]}
    old = {'c': {'status': 'training_accepted', 'arm': 'C_synth_elements', 'run_dir': '/old',
                 'terminal_record': {'rjob': 'old'}}}
    report = make_report(s, pilot, {}, NOW, old)
    row = next(row for row in report['running'] if row[0].startswith('C：'))
    assert row[1] == '训练已提交，等待整机卡位'
    assert s['tasks']['eval_arm_c']['artifact_status'] == 'inference_complete'


def test_hourly_archive_is_idempotent_and_preserves_history(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    (tmp_path / 'portal_src').mkdir()
    (tmp_path / 'portal_src/pilot_qwen35.json').write_text('{}')
    (root / 'pilot_watch.latest.json').write_text(json.dumps(snapshot()))
    out = tmp_path / 'public'
    first = publish(root, out, NOW)
    content = (out / first['file']).read_bytes()
    assert publish(root, out, NOW + dt.timedelta(minutes=59))['status'] == 'not_due'
    later = publish(root, out, NOW + dt.timedelta(hours=1))
    assert (out / first['file']).read_bytes() == content
    assert first['file'] in (out / later['file']).read_text()
    assert len(list(out.glob('20*.html'))) == 2
    assert json.loads((root / 'hourly_report.latest.json').read_text())['stale'] is True


def test_public_page_escapes_data_and_uses_light_utf8():
    report = make_report(snapshot(), {}, {}, NOW)
    report['completed'][0][1] = '<script>unsafe</script>'
    page, _ = render(report)
    assert 'charset="utf-8"' in page[:1024]
    assert 'data-theme="light"' in page[:1024] and "||'light'" in page[:1024]
    assert '<script>unsafe</script>' not in page
    assert '&lt;script&gt;unsafe' in page
    assert '/data/' not in page
