"""Progress summaries must not invent an ETA or turn saved steps into acceptance."""
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_hourly_report import (  # noqa: E402
    add_official_reference,
    lookup_missing_job,
    make_report,
    newer_logged_exposure,
    publish,
    recorded_acceptances,
    render,
    retained_success,
    speed_window,
    verified_page_exposure,
)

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


@pytest.fixture(scope='module')
def long_training_rows():
    # Four 60-second saves in the window, plus later records which the watch has not observed.
    return [str({'loss': '0.1', 'grad_norm': '1', 'global_step/max_steps': f'{n}/7817',
                 'elapsed_time': f'{n * 18 + n // 500 * 60}s'}) for n in range(100, 2105)]


def test_finish_estimate_includes_saves_and_uses_the_observation_time(long_training_rows):
    s = snapshot(age=240)
    s['tasks']['train_arm_c']['training_steps'][0] = 2100
    report = make_report(s, {}, {'c': {'text': '\n'.join(long_training_rows), 'mtime': NOW.timestamp()}}, NOW)
    rate = report['rate_windows']['c']
    assert (rate['first_step'], rate['last_step'], rate['seconds_per_step']) == (100, 2100, 18.12)
    # Use the stored observation, not the later time the HTML was generated.
    finish = dt.datetime.fromisoformat(s['observed_at']) + dt.timedelta(seconds=(7817 - 2100) * 18.12)
    local = finish.astimezone(dt.timezone(dt.timedelta(hours=8)))
    assert rate['projected_training_finish'] == local.isoformat(timespec='minutes')
    assert f'{local:%m-%d %H:%M}（北京时间）' in report['running'][2][2]


@pytest.mark.parametrize('problem', ['gap', 'duplicate', 'reordered', 'clock_reset', 'different_budget'])
def test_unreliable_long_window_does_not_fall_back_to_last_twenty(long_training_rows, problem):
    rows = long_training_rows.copy()
    if problem == 'gap':
        rows.pop(1000)
    elif problem == 'duplicate':
        rows.insert(1000, rows[1000])
    elif problem == 'reordered':
        rows[1000], rows[1001] = rows[1001], rows[1000]
    elif problem == 'clock_reset':
        rows[1000] = rows[1000].replace('19920s', '1s')
    else:
        rows[1000] = rows[1000].replace('/7817', '/9999')
    assert speed_window({'text': '\n'.join(rows), 'mtime': NOW.timestamp()}, [2100, 7817], NOW) is None


@pytest.fixture
def prefix_inputs(tmp_path):
    folder = tmp_path / 'audit'
    folder.mkdir()

    def put(name, obj):
        raw = json.dumps(obj).encode()
        (folder / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    previous = NOW - dt.timedelta(minutes=2)
    training = tmp_path / 'training'
    training.mkdir()
    (training / 'platform.latest.json').write_text(json.dumps({'returncode': 0, 'epoch': NOW.timestamp(),
        'job': {'metadata': {'name': 'training-1', 'uid': 'uid-1'}, 'status': {'phase': 'Running'}}}))
    train = {'platform': {'phase': 'Running'}, 'rjob': 'training-1', 'run_dir': '/runs/A-run',
             'training_steps': [75, 20304]}
    checkpoint = '/assets/A-run/v0/checkpoint-50'
    counts = {'planned_unique': 204276, 'consumed_unique': 512, 'occurrences': 513, 'supervised_tokens': 800}
    contract = {'world': 16, 'step': 50, 'training_rjob': 'training-1', 'training_uid': 'uid-1',
                'checkpoint': checkpoint, 'checkpoint_root': '/assets/A-run', 'output': '/reports/run.json'}
    source = {'status': 'actual_training_prefix_by_language_verified', 'at': previous.isoformat(),
              'world': 16, 'per_rank': 800, 'step': 50, 'checkpoint': checkpoint, 'synthetic': counts,
              'trace_rows': 12800, 'all_supervised_tokens': 12000, 'inputs_sha256': put('inputs.json', contract)}
    verified = {'status': 'verified_logged_training_inputs_at_50_only', 'at': NOW.isoformat(),
                'training_uid': 'uid-1', 'synthetic': counts, 'trace_rows': 12800,
                'phase': 'Succeeded', 'client_exit': 0, 'business_exit': 0,
                'writer_node': 'node1', 'reader_node': 'node2',
                'all_supervised_tokens': 12000, 'report_jfs': '/reports/run.json', 'sha256': put('result.json', source)}
    pin = {'directory': folder.name, 'run_dir': train['run_dir'], 'training_directory': training.name,
           'verification_sha256': put('verified_host_readback.json', verified)}
    return pin, train


def test_hourly_exposure_remains_at_audited_step_and_separate_from_scores(tmp_path, prefix_inputs):
    pin, train = prefix_inputs
    root, out = tmp_path / 'run', tmp_path / 'public'
    root.mkdir()
    (tmp_path / 'audit').rename(root / 'audit')
    (tmp_path / 'training').rename(root / 'training')
    (tmp_path / 'portal_src').mkdir()
    (tmp_path / 'portal_src/pilot_qwen35.json').write_text(json.dumps({'synthetic_page_audit': pin}))
    watch = {'observed_at': NOW.isoformat(), 'tasks': {'train_arm_a_retry2': train}}
    (root / 'pilot_watch.latest.json').write_text(json.dumps(watch))
    publish(root, out, NOW)
    record = json.loads((root / 'hourly_report.latest.json').read_bytes())
    assert record['verified_finetuned_scores'] == 0
    assert record['synthetic_page_exposure']['step'] == 50
    for name in ('latest.md', 'latest.html'):
        text = (out / name).read_text()
        assert '第 50 步已实际见过 512 / 204,276' in text
        assert '513 / 12,800 次（4.01%）' in text


@pytest.mark.parametrize('problem', [None, 'prior_changed', 'wrong_run', 'future', 'future_proof', 'same_node',
                                     'failed', 'wrong_denominator', 'replaced_health', 'visits_exceed_new_rows'])
def test_newer_trace_extends_this_checkpoint_or_falls_back_to_it(tmp_path, prefix_inputs, problem):
    saved_pin, train = prefix_inputs
    stamp = NOW.isoformat()
    saved = verified_page_exposure(tmp_path, saved_pin, train, stamp)
    folder = tmp_path / 'trace'
    folder.mkdir()

    def put(name, doc):
        raw = json.dumps(doc).encode()
        (folder / name).write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    step = 80 if problem == 'future' else 64
    rows = step * 256
    counts = {'consumed_unique': 600, 'planned_unique': 204276, 'occurrences': 605, 'supervised_tokens': 890}
    if problem == 'visits_exceed_new_rows':
        counts['occurrences'] = rows
    h = {'uid': 'uid-1', 'rjob': 'training-1', 'run_dir': train['run_dir'], 'training_steps': [step, 20304],
         'healthy_running': True, 'at': stamp}
    x = {'training_uid': 'uid-1', 'training_job': 'training-1', 'step': step, 'budget': 20304, 'output': '/reports/trace',
         'previous_sha256': saved['result_sha256'], 'prior_proof_sha256': saved['verification_sha256'],
         'health': str(folder / 'health.json'), 'health_sha256': put('health.json', h)}
    r = {'status': 'verified_logged_A_inputs_through_observed_step', 'inputs_sha256': put('inputs.json', x),
         'step': step, 'budget': 20304, 'world': 16, 'per_rank': step * 16, 'synthetic': counts,
         'observed_rows': rows + (problem == 'wrong_denominator'), 'all_supervised_tokens': 20000,
         'prior_result_sha256': 'other' if problem == 'prior_changed' else x['previous_sha256'], 'prior_step': 50,
         'health_sha256': x['health_sha256'], 'training_rjob': 'training-1', 'training_observed_at': stamp,
         'training_uid': 'other' if problem == 'wrong_run' else 'uid-1', 'at': stamp}
    p = {'result_sha256': put('result.json', r), 'cpu_terminal': 'Succeeded', 'released': True,
         'business_exit': int(problem == 'failed'), 'client_exit': 0,
         'writer_node': 'node1', 'reader_node': 'node1' if problem == 'same_node' else 'node2',
         'previous_saved_step': 50, 'verified_step': step, 'training_uid': 'uid-1', 'training_observed_at': stamp,
         'at': (NOW + dt.timedelta(hours=int(problem == 'future_proof'))).isoformat(), 'rows': rows,
         'synthetic': counts, 'all_supervised_tokens': 20000, 'jfs': x['output']}
    pin = {'directory': folder.name, 'verification_sha256': put('verified.json', p)}
    if problem == 'replaced_health':
        (folder / 'health.json').write_text('{}')
    got = newer_logged_exposure(tmp_path, pin, train, saved, stamp)
    if problem:
        assert got == saved
    else:
        assert (got['step'], got['unique'], got['source_kind']) == (64, 600, 'logged_prefix')


@pytest.mark.parametrize('change', ['different_job', 'same_job_other_run', 'ahead_of_snapshot',
                                    'after_snapshot', 'changed_report', 'changed_proof', 'failed',
                                    'reused_rjob_name', 'old_cluster_observation'])
def test_hourly_never_assigns_unverified_or_future_inputs_to_training(tmp_path, prefix_inputs, change):
    pin, train = prefix_inputs
    observed_at = NOW
    if change == 'different_job':
        train['rjob'] = 'training-2'
    elif change == 'same_job_other_run':
        train['run_dir'] = '/new/A-run'
    elif change == 'ahead_of_snapshot':
        train['training_steps'][0] = 49
    elif change == 'after_snapshot':
        observed_at -= dt.timedelta(seconds=1)
    elif change == 'failed':
        train['client_exit'] = '1'
    elif change in ('reused_rjob_name', 'old_cluster_observation'):
        path = tmp_path / 'training/platform.latest.json'
        capture = json.loads(path.read_bytes())
        if change == 'reused_rjob_name':
            capture['job']['metadata']['uid'] = 'uid-2'
        else:
            capture['epoch'] -= 301
        path.write_text(json.dumps(capture))
    else:
        name = 'result.json' if change == 'changed_report' else 'verified_host_readback.json'
        with (tmp_path / 'audit' / name).open('a') as stream:
            stream.write(' ')
    assert verified_page_exposure(tmp_path, pin, train, observed_at.isoformat()) is None


@pytest.mark.parametrize('change', [None, 'other_uid', 'failed_replica', 'wrong_path', 'partial_steps',
                                    'tampered_terminal', 'unverified'])
def test_preserved_terminal_keeps_only_its_own_dated_page_count(tmp_path, prefix_inputs, change):
    pin, train = prefix_inputs
    train.update(platform={'phase': 'Succeeded'}, training_steps=[20304, 20304], client_exit='0')
    terminal = {'status': {'phase': 'Succeeded', 'taskStatuses': {'worker': {'succeeded': 2}}},
                'uid': 'uid-1', 'rjob': train['rjob'], 'run_dir': train['run_dir'],
                'client_exit': 0, 'observed_at': NOW.isoformat()}
    if change == 'other_uid':
        terminal['uid'] = 'other-uid'
    elif change == 'failed_replica':
        terminal['status']['taskStatuses']['worker'] = {'succeeded': 1, 'failed': 1}
    elif change == 'wrong_path':
        terminal['run_dir'] = '/another/A-run'
    elif change == 'partial_steps':
        train['training_steps'][0] -= 1
    raw = json.dumps(terminal).encode()
    folder = tmp_path / 'training'
    (folder / 'terminal.json').write_bytes(raw + (b' ' if change == 'tampered_terminal' else b''))
    if change != 'unverified':
        (folder / 'platform_terminal_verified.json').write_text(json.dumps({
            'status': 'diagnostic_platform_success_released', 'client_gone': True, 'world_size': 16,
            'uid': terminal['uid'], 'rjob': train['rjob'], 'at': NOW.isoformat(),
            'terminal_sha256': hashlib.sha256(raw).hexdigest()}))
    # The platform sample for the old active phase is stale by now.
    exposure = verified_page_exposure(tmp_path, pin, train, (NOW + dt.timedelta(days=3)).isoformat())
    if change is None:
        assert (exposure['step'], exposure['unique']) == (50, 512)
    else:
        assert exposure is None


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


def test_closing_snapshot_rejects_mismatched_download_and_missing_pairs_without_replacing_latest(tmp_path):
    root, out = tmp_path / 'run', tmp_path / 'public'
    root.mkdir()
    (tmp_path / 'portal_src').mkdir()
    (tmp_path / 'portal_src/pilot_qwen35.json').write_text('{}')
    (root / 'pilot_watch.latest.json').write_text(json.dumps(snapshot()))
    first = publish(root, out, NOW)
    before = (out / first['file']).read_bytes()
    (out / 'final-comparison.html').write_bytes(b'print-page')
    (out / 'final-comparison.md').write_bytes(b'approved')
    evidence = tmp_path / 'browser.json'
    evidence.write_text(json.dumps({'status': 200, 'downloaded_the_signed_markdown': True,
                                    'html_sha256': hashlib.sha256(b'print-page').hexdigest(),
                                    'markdown_sha256': hashlib.sha256(b'approved').hexdigest()}))
    soon = NOW + dt.timedelta(seconds=20)
    with pytest.raises(ValueError, match='all 18 paired comparisons'):
        publish(root, out, soon, final_receipt=evidence)
    (out / 'final-comparison.md').write_bytes(b'changed after verification')
    with pytest.raises(ValueError, match='does not match'):
        publish(root, out, soon, final_receipt=evidence)
    assert (out / 'latest.html').read_bytes() == (out / first['file']).read_bytes() == before
    assert 'final_document_sha256' not in json.loads((root / 'hourly_report.latest.json').read_text())


def test_late_writes_dont_skip_a_clock_hour_or_backfill_missing_hours(tmp_path):
    root, out = tmp_path / 'run', tmp_path / 'public'
    root.mkdir()
    (tmp_path / 'portal_src').mkdir()
    (tmp_path / 'portal_src/pilot_qwen35.json').write_text('{}')
    (root / 'pilot_watch.latest.json').write_text(json.dumps(snapshot()))
    late = NOW + dt.timedelta(minutes=58)
    first = publish(root, out, late)
    previous = root / 'hourly_report.latest.json'
    stamped = json.loads(previous.read_bytes())
    stamped['generated_at'] = late.astimezone(dt.timezone.utc).isoformat().replace('+00:00', 'Z')
    previous.write_text(json.dumps(stamped))
    assert publish(root, out, late + dt.timedelta(minutes=1))['status'] == 'not_due'
    second = publish(root, out, late + dt.timedelta(minutes=4))
    third = publish(root, out, late + dt.timedelta(hours=4))
    assert len(list(out.glob('20*.html'))) == 3
    assert first['file'] in (out / second['file']).read_text()
    assert second['file'] in (out / third['file']).read_text()


@pytest.fixture
def reference(tmp_path):
    root = tmp_path / 'pilot'
    folder = root / 'ref1'
    folder.mkdir(parents=True)
    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return hashlib.sha256(path.read_bytes()).hexdigest()
    pin = put(folder/'contract.json', {'model': 'm', 'pages': 1651, 'gt_sha256': 'gt'})
    ident = put(folder/'infer_identity.json', {'name': 'infer-job', 'uid': 'infer-uid',
                                               'replica': 'replica-0', 'replica_uid': 'replica-uid'})
    put(root/'official_benchmark_watch.json', {'directory': 'ref1', 'model': 'm', 'display': 'Reference',
                                               'contract_sha256': pin, 'infer_identity_sha256': ident,
                                               'infer_worker_host': 'cpu-worker', 'infer_started_at': NOW.isoformat()})
    obs = {'processed': 80, 'expected': 1651, 'model': 'm', 'contract_sha256': pin,
           'status_counts': {'ok': 79, 'truncated': 1}, 'phase': 'predicting', 'worker_host': 'cpu-worker',
           'observed_at': NOW.isoformat().replace('+00:00', 'Z')}
    put(folder/'inference_progress.json', obs)
    return root, folder, obs, put


def test_reference_progress_is_separate_and_stale_rows_are_dated(reference):
    root, _, _, _ = reference
    report = make_report(snapshot(), {}, {}, NOW)
    count = report['verified_finetuned_scores']
    assert add_official_reference(root, report, NOW)
    assert any('80 / 1,651' in r[1] and '正常 79，截断 1' in r[1] for r in report['running'])
    assert report['verified_finetuned_scores'] == count
    stale = make_report(snapshot(), {}, {}, NOW)
    add_official_reference(root, stale, NOW + dt.timedelta(minutes=20))
    assert not any('参考模型' in r[0] for r in stale['running'])
    assert any('80 / 1,651' in r[1] and '超过 15 分钟' in r[1] for r in stale['remaining'])


@pytest.mark.parametrize('damage', ['count', 'failure', 'registration', 'stopped', 'unknown_count',
                                    'old_worker', 'no_timezone', 'wrong_published_score'])
def test_unverified_reference_cannot_add_a_score(reference, damage):
    root, folder, obs, put = reference
    if damage == 'count':
        put(folder/'inference_progress.json', {**obs, 'processed': 1651})
    elif damage == 'failure':
        (folder/'infer.client_exit').write_text('1\n')
    elif damage == 'registration':
        p = root/'official_benchmark_watch.json'
        put(p, {**json.loads(p.read_bytes()), 'directory': '../unrelated'})
    elif damage == 'stopped':
        put(folder/'inference_progress.json', {**obs, 'phase': 'service_error_stopped'})
    elif damage == 'unknown_count':
        put(folder/'inference_progress.json', {**obs, 'status_counts': {'unknown': 80}})
    elif damage == 'old_worker':
        put(folder/'inference_progress.json', {**obs, 'worker_host': 'prior-worker'})
    elif damage == 'no_timezone':
        put(folder/'inference_progress.json', {**obs, 'observed_at': '2026-11-29T14:00:00'})
    else:
        put(folder/'published.json', {'status': 'verified_published', 'summary_sha256': 'wrong'})
    report = make_report(snapshot(), {}, {}, NOW)
    add_official_reference(root, report, NOW)
    assert not any('参考模型' in r[0] for r in report['completed'] + report['running'])
    assert any('参考模型' in r[0] for r in report['remaining'])


@pytest.mark.parametrize('mismatch', ['score', 'healthy', 'web_cell', 'new_job', 'old_terminal',
                                      'new_score_job', 'failed_after_publication', 'different_raw_output'])
def test_reference_score_requires_the_same_published_receipt(reference, mismatch):
    root, folder, obs, put = reference
    v = {'name': 'm', 'status': 'score_verified', 'overall': 88.237, 'pages': 1651, 'healthy': False}
    final = {**obs, 'processed': 1651, 'status_counts': {'ok': 1651}, 'phase': 'full_inference_complete'}
    raw_sha = 'a' * 64
    put(folder/'inference_progress.json', final)
    raw_receipt = put(folder/'inference_complete.json', {**final, 'raw_sha256': raw_sha})
    score = {'status': 'verified', 'contract_sha256': obs['contract_sha256'], 'raw_sha256': raw_sha,
             'gt_sha256': 'gt', 'models': [v]}
    digest = put(folder/'score_complete.json', score)
    put(folder/'score_identity.json', {'name': 'score-job', 'uid': 'score-uid',
                                        'replica': 'score-0', 'replica_uid': 'score-replica-uid'})
    for stage, prod in [('infer', raw_receipt), ('score', digest)]:
        ident = json.loads((folder/f'{stage}_identity.json').read_bytes())
        put(folder/f'{stage}_terminal.json', {**ident, 'phase': 'Succeeded', 'product_sha256': prod})
        for kind in ('business', 'client'):
            (folder/f'{stage}.{kind}_exit').write_bytes(b'0\n')
    receipt = {'status': 'verified_published', 'http_status': 200, 'summary_sha256': digest,
               'cells': ['Reference', 'OCR', '88.24 †', '72.00', '71.00']}
    put(folder/'published.json', receipt)
    table = root.parent/'bench/runs/official1651/report.json'
    put(table, {'provenance': {'gt_sha256': 'gt'}, 'models': {'m': {**v, 'verification': {'sha256': digest}}}})
    report = make_report(snapshot(), {}, {}, NOW)
    add_official_reference(root, report, NOW)
    assert any('88.24 †' in r[1] for r in report['completed'])
    assert report['verified_finetuned_scores'] == 0
    changed = json.loads(table.read_bytes())
    if mismatch == 'score':
        changed['models']['m']['overall'] = 90
    elif mismatch == 'healthy':
        changed['models']['m']['healthy'] = True
    elif mismatch == 'web_cell':
        put(folder/'published.json', {**receipt, 'cells': ['Reference', 'OCR', '88.24', '72.00', '71.00']})
    elif mismatch in ('new_job', 'new_score_job', 'old_terminal'):
        name = {'new_job': 'infer_identity', 'new_score_job': 'score_identity', 'old_terminal': 'infer_terminal'}[mismatch]
        path = folder / (name + '.json')
        put(path, {**json.loads(path.read_bytes()), 'uid': 'other-uid'})
    elif mismatch == 'failed_after_publication':
        (folder/'score.business_exit').write_bytes(b'1\n')
    elif mismatch == 'different_raw_output':
        # All inference-side records agree on new predictions, but the score still used the old ones.
        new_digest = put(folder/'inference_complete.json', {**final, 'raw_sha256': 'b' * 64})
        path = folder/'infer_terminal.json'
        put(path, {**json.loads(path.read_bytes()), 'product_sha256': new_digest})
    put(table, changed)
    fresh = make_report(snapshot(), {}, {}, NOW)
    add_official_reference(root, fresh, NOW)
    assert not any('参考模型' in r[0] for r in fresh['completed'])


def test_public_page_escapes_data_and_uses_light_utf8():
    report = make_report(snapshot(), {}, {}, NOW)
    report['completed'][0][1] = '<script>unsafe</script>'
    page, _ = render(report)
    assert 'charset="utf-8"' in page[:1024]
    assert 'data-theme="light"' in page[:1024] and "||'light'" in page[:1024]
    assert '<script>unsafe</script>' not in page
    assert '&lt;script&gt;unsafe' in page
    assert '/data/' not in page


@pytest.fixture
def retained(tmp_path):
    job, name = 'ws-pilot-inference-b', 'eval_arm_b_retry1'
    s = snapshot()
    s['tasks']['train_arm_b'] = {'platform': {'phase': 'Succeeded'}, 'client_exit': '0',
                                'run_dir': '/run-b', 'rjob': 'job-b'}
    s['tasks']['accept_arm_b'] = {'platform': {'phase': 'Succeeded'}, 'client_exit': '0',
                                 'business_exit': '0', 'artifact_status': 'training_accepted'}
    binding = {}
    for key, content in {'client_log': 'rjob=shai-core/' + job, 'client_exit': '0\n',
                         'business_exit': '0\n', 'completion': '{"status":"inference_complete"}'}.items():
        p = tmp_path / key
        p.write_text(content)
        binding[key] = str(p)
    s['tasks'][name] = {'platform': None, 'rjob': job, 'client_exit': '0', 'business_exit': '0',
                        'artifact_status': 'inference_complete', 'completion_path': binding['completion']}
    s['platform_query_error'] = {'returncode': 1, 'stderr':
        f'Error from server (NotFound): rjobs.rjob.brainpp.cn "{job}" not found\n'}
    record = {'schema': 1, 'status': 'successful_terminal_preserved', 'job': job, 'uid': 'uid-b',
              'label': 'arm-b-v2', 'task_name': name, 'role': 'inference', 'replicas_requested': 1,
              'terminal': {'phase': 'Succeeded', 'finishTime': NOW.isoformat(),
                           'taskStatuses': {'worker': {'succeeded': 1}}},
              'bound_files': {p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                              for p in binding.values()}, 'source_files': {}}
    ledger_path = tmp_path / (job + '.json')
    ledger_path.write_text(json.dumps(record))
    pilot = {'runs': [{'arm': 'B_synth', 'stages': {
        stage: {'results': {key: {'status': 'verified'} for key in ('official', 'real', 'synthetic')}}
        for stage in ('one', 'two')}}]}
    receipt = {'b': {'status': 'training_accepted', 'arm': 'B_synth', 'run_dir': '/run-b',
                     'terminal_record': {'rjob': 'job-b'}}}
    return s, {'actions': {name: binding}}, tmp_path, ledger_path, pilot, receipt


def test_collected_success_finishes_report_without_changing_watcher(retained):
    s, config, ledger, _, pilot, receipt = retained
    projection, evidence = retained_success(s, config, ledger, NOW)
    report = make_report(projection, pilot, {}, NOW, receipt)
    assert len(evidence) == 1
    assert not any(row[0].startswith('B：') for row in report['running'])
    assert s['tasks']['eval_arm_b_retry1']['platform'] is None
    # A subsequent pending training attempt still invalidates the old completion.
    projection['tasks']['train_arm_b_retry1'] = {'platform': {'phase': 'Pending'},
                                               'rjob': 'new-job', 'run_dir': '/new-run'}
    report = make_report(projection, pilot, {}, NOW, receipt)
    assert any(row[0].startswith('B：') for row in report['running'])


def not_found_line(job):
    return f'Error from server (NotFound): rjobs.rjob.brainpp.cn "{job}" not found\n'


def bounded_stderr(fragment, final_line, size=3000):
    padding = size - len(fragment) - 1 - len(final_line)
    assert padding >= 0
    return fragment + '\n' + '\n' * padding + final_line


def test_complete_notfound_survives_the_watchers_clipped_stderr(retained):
    s, config, ledger, _, pilot, receipt = retained
    full = ''.join(not_found_line(f'ws-old-job-{i:04d}') for i in range(80))
    full += not_found_line('ws-pilot-inference-b')
    stderr = full[-3000:]
    assert not stderr.startswith('Error from server')
    s['platform_query_error']['stderr'] = stderr
    original = json.loads(json.dumps(s))
    projection, evidence = retained_success(s, config, ledger, NOW)
    assert list(evidence) == ['eval_arm_b_retry1']
    assert s == original
    report = make_report(projection, pilot, {}, NOW, receipt)
    assert not any(row[0].startswith('B：') for row in report['running'])


@pytest.mark.parametrize('case', [
    'fragment_only', 'short_tail', 'long_tail', 'forbidden_prefix', 'unknown_prefix',
    'wrong_resource', 'trailing_forbidden', 'trailing_timeout', 'trailing_partial',
])
def test_clipped_stderr_never_proves_absence_from_partial_or_unknown_errors(retained, case):
    s, config, ledger, _, _, _ = retained
    fragment = 'ob.brainpp.cn "ws-clipped-job" not found'
    final = not_found_line('ws-pilot-inference-b')
    size = 3000
    if case == 'fragment_only':
        fragment = 'ob.brainpp.cn "ws-pilot-inference-b" not found'
        final = not_found_line('ws-other-job')
    elif case in ('short_tail', 'long_tail'):
        size += -1 if case == 'short_tail' else 1
    elif case == 'forbidden_prefix':
        fragment = 'Error from server (Forbidden): access denied'
    elif case == 'unknown_prefix':
        fragment = 'unrecognized failure "ws-clipped-job" not found'
    elif case == 'wrong_resource':
        fragment = 'pods.rjob.brainpp.cn "ws-clipped-job" not found'
    elif case == 'trailing_forbidden':
        final += 'Error from server (Forbidden): access denied\n'
    elif case == 'trailing_timeout':
        final += 'context deadline exceeded\n'
    elif case == 'trailing_partial':
        final += 'Error from server (NotF'
    s['platform_query_error']['stderr'] = bounded_stderr(fragment, final, size)
    original = json.loads(json.dumps(s))
    projection, evidence = retained_success(s, config, ledger, NOW)
    assert evidence == {}
    assert projection == s == original


@pytest.mark.parametrize('first_line', ['', ' ', '\t'])
def test_only_the_physical_first_line_can_be_a_clipped_notfound(retained, first_line):
    s, config, ledger, _, _, _ = retained
    fragment = first_line + '\nob.brainpp.cn "ws-clipped-job" not found'
    s['platform_query_error']['stderr'] = bounded_stderr(
        fragment, not_found_line('ws-pilot-inference-b'))
    projection, evidence = retained_success(s, config, ledger, NOW)
    assert evidence == {}
    assert projection == s


@pytest.fixture
def retained_training(retained):
    s, config, ledger, path, _, _ = retained
    name, job = 'train_arm_a_retry6', 'ws-pilot-training-a16'
    old_binding = config['actions']['eval_arm_b_retry1']
    binding = {key: old_binding[key] for key in ('client_log', 'client_exit')}
    Path(binding['client_log']).write_text('rjob=shai-core/' + job)
    config = {'watched': {name: {**binding, 'training': True, 'expected_replicas': 2}}}
    s['tasks'] = {name: {'platform': None, 'rjob': job, 'client_exit': '0',
                         'run_dir': '/run-a16', 'training_steps': [20304, 20304]}}
    s['platform_query_error']['stderr'] = (
        f'Error from server (NotFound): rjobs.rjob.brainpp.cn "{job}" not found\n')
    record = json.loads(path.read_text())
    record.update(job=job, uid='uid-a16', label='arm-a-v2', task_name=name,
                  role='training', replicas_requested=2,
                  bound_files={p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                               for p in binding.values()})
    record['terminal']['taskStatuses']['worker'] = {'succeeded': 2}
    path = ledger / (job + '.json')
    path.write_text(json.dumps(record))
    return s, config, ledger, path, name


@pytest.mark.parametrize('section', ['watched', 'actions'])
def test_retained_two_node_training_uses_configured_topology(retained_training, section):
    s, config, ledger, _, name = retained_training
    config = {section: config['watched']}
    original = json.loads(json.dumps(s))
    projection, evidence = retained_success(s, config, ledger, NOW)
    assert list(evidence) == [name]
    assert projection['tasks'][name]['platform']['taskStatuses']['worker'] == {'succeeded': 2}
    assert s == original


@pytest.mark.parametrize('case', [
    'missing_count', 'wrong_count', 'boolean_count', 'float_count', 'string_count', 'zero_count',
    'negative_count', 'null_count', 'record_count', 'record_float', 'partial_success',
    'excess_success', 'float_success', 'active_replica', 'stopped_replica', 'failed_replica',
    'missing_binding', 'duplicate_binding',
])
def test_retained_training_rejects_unbound_or_incomplete_topology(retained_training, case):
    s, config, ledger, path, name = retained_training
    binding = config['watched'][name]
    record = json.loads(path.read_text())
    worker = record['terminal']['taskStatuses']['worker']
    if case == 'missing_count':
        binding.pop('expected_replicas')
    elif case in ('wrong_count', 'boolean_count', 'float_count', 'string_count',
                  'zero_count', 'negative_count', 'null_count'):
        binding['expected_replicas'] = {
            'wrong_count': 1, 'boolean_count': True, 'float_count': 2.0,
            'string_count': '2', 'zero_count': 0, 'negative_count': -2, 'null_count': None,
        }[case]
    elif case == 'record_count':
        record['replicas_requested'] = 1
    elif case == 'record_float':
        record['replicas_requested'] = 2.0
    elif case in ('partial_success', 'excess_success', 'float_success'):
        worker['succeeded'] = {'partial_success': 1, 'excess_success': 3, 'float_success': 2.0}[case]
    elif case in ('active_replica', 'stopped_replica', 'failed_replica'):
        worker[case.split('_')[0]] = 1
    elif case == 'missing_binding':
        config.clear()
    elif case == 'duplicate_binding':
        config['actions'] = {name: dict(binding)}
    path.write_text(json.dumps(record))
    original = json.loads(json.dumps(s))
    projection, evidence = retained_success(s, config, ledger, NOW)
    assert evidence == {}
    assert projection == s == original


@pytest.mark.parametrize('case', ['timeout', 'timeout_string', 'malformed_stderr', 'zero_returncode',
                                 'forbidden', 'mixed_error', 'wrong_notfound', 'stale',
                                 'changed_log', 'wrong_role', 'wrong_attempt', 'active_replica',
                                 'changed_completion', 'changed_source', 'live_failed', 'new_pending',
                                 'missing_bound_file', 'wrong_exit'])
def test_retention_never_converts_unknown_or_changed_attempt_to_success(retained, case):
    s, config, ledger, path, _, _ = retained
    task = s['tasks']['eval_arm_b_retry1']
    record = json.loads(path.read_text())
    if case in ('timeout', 'forbidden'):
        s['platform_query_error']['stderr'] = {'timeout': 'deadline exceeded', 'forbidden': 'Forbidden'}[case]
    elif case == 'timeout_string':
        s['platform_query_error'] = 'Command brainctl timed out after 25 seconds'
    elif case == 'malformed_stderr':
        s['platform_query_error']['stderr'] = None
    elif case == 'zero_returncode':
        s['platform_query_error']['returncode'] = 0
    elif case == 'mixed_error':
        s['platform_query_error']['stderr'] += 'Forbidden\n'
    elif case == 'wrong_notfound':
        s['platform_query_error']['stderr'] = s['platform_query_error']['stderr'].replace('inference-b', 'other')
    elif case == 'stale':
        s['observed_at'] = (NOW - dt.timedelta(seconds=301)).isoformat()
    elif case == 'changed_log':
        (ledger / 'client_log').write_text('rjob=ws-another')
    elif case == 'wrong_role':
        record['role'] = 'training'
    elif case == 'wrong_attempt':
        record['task_name'] = 'eval_arm_b'
    elif case == 'active_replica':
        record['terminal']['taskStatuses']['worker']['active'] = 1
    elif case == 'changed_completion':
        (ledger / 'completion').write_text('{')
    elif case == 'changed_source':
        record['source_files'][str(ledger / 'absent')] = 'old-digest'
    elif case == 'live_failed':
        task['platform'] = {'phase': 'Failed'}
    elif case == 'new_pending':
        task['platform'] = {'phase': 'Pending'}
    elif case == 'missing_bound_file':
        record['bound_files'].pop(str(ledger / 'client_log'))
    elif case == 'wrong_exit':
        task['client_exit'] = '143'
    path.write_text(json.dumps(record))
    projection, evidence = retained_success(s, config, ledger, NOW)
    assert evidence == {}
    assert projection == s


def test_platform_timeout_still_publishes_known_scores_without_claiming_runtime(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    (tmp_path / 'portal_src').mkdir()
    pilot = {'runs': [{'arm': 'B_synth', 'stages': {
        stage: {'results': {key: {'status': 'verified'} for key in ('official', 'real', 'synthetic')}}
        for stage in ('one', 'two')}}]}
    (tmp_path / 'portal_src/pilot_qwen35.json').write_text(json.dumps(pilot))
    state = snapshot(None)
    state['platform_query_error'] = 'Command brainctl timed out after 25 seconds'
    (root / 'pilot_watch.latest.json').write_text(json.dumps(state))
    out = tmp_path / 'public'
    result = publish(root, out, NOW)
    report = json.loads((root / 'hourly_report.latest.json').read_text())
    assert result['status'] == 'hourly_report_published'
    assert report['verified_finetuned_scores'] == 6
    assert report['retained_terminal_evidence'] == {}
    assert report['rate_windows'] == {}
    row = next(row for row in report['running'] if row[0].startswith('C：'))
    assert row[1] == '最近进度 50 / 7,817 步；运行状态待核对'
    assert 'timed out' not in (out / result['file']).read_text()


def test_new_report_version_creates_revision_and_keeps_old_archive(tmp_path):
    root = tmp_path / 'run'
    root.mkdir()
    (tmp_path / 'portal_src').mkdir()
    (tmp_path / 'portal_src/pilot_qwen35.json').write_text('{}')
    (root / 'pilot_watch.latest.json').write_text(json.dumps(snapshot()))
    out = tmp_path / 'public'
    first = publish(root, out, NOW)
    original = (out / first['file']).read_bytes()
    receipt = root / 'hourly_report.latest.json'
    old = json.loads(receipt.read_text())
    old.pop('report_version')
    receipt.write_text(json.dumps(old))
    revision = publish(root, out, NOW + dt.timedelta(minutes=5))
    assert revision['status'] == 'hourly_report_published'
    assert first['file'] != revision['file']
    assert (out / first['file']).read_bytes() == original
    assert publish(root, out, NOW + dt.timedelta(minutes=6))['status'] == 'not_due'


@pytest.fixture
def historical_acceptance(retained):
    s, config, ledger, path, pilot, receipts = retained
    name, job = 'accept_arm_b', 'ws-pilot-accept-b'
    s['tasks']['train_arm_b']['platform'] = None
    s['tasks']['train_arm_b']['training_steps'] = [798, 798]
    binding = {}
    for key, content in {'client_log': 'rjob=shai-core/' + job, 'client_exit': '0\n',
                         'business_exit': '0\n', 'completion': json.dumps(receipts['b'])}.items():
        p = ledger / ('accept_' + key)
        p.write_text(content)
        binding[key] = str(p)
    s['tasks'][name] = {'platform': None, 'rjob': job, 'client_exit': '0', 'business_exit': '0',
                        'artifact_status': 'training_accepted', 'completion_path': binding['completion']}
    config['actions'][name] = binding
    record = json.loads(path.read_text())
    record.update(job=job, task_name=name, role='acceptance',
                  bound_files={p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                               for p in binding.values()})
    path = ledger / (job + '.json')
    path.write_text(json.dumps(record))
    s['platform_query_error'] = 'Command brainctl timed out after 25 seconds'
    return s, config, ledger, path, pilot, receipts


@pytest.mark.parametrize('error', ['timeout after 25s', {'returncode': 1, 'stderr': 'Forbidden'}])
def test_unavailable_platform_preserves_bound_history_hint_without_promoting_success(
        historical_acceptance, error):
    s, config, ledger, _, pilot, receipts = historical_acceptance
    s['platform_query_error'] = error
    original = json.loads(json.dumps(s))
    projected, retained = retained_success(s, config, ledger, NOW)
    history = recorded_acceptances(projected, config, ledger)
    report = make_report(projected, pilot, {}, NOW, receipts, history)
    assert list(history) == ['B_synth']
    assert retained == {} and projected == original and s == original
    assert report['verified_finetuned_scores'] == 6 and report['rate_windows'] == {}
    assert not any(row[0].startswith('B：') and row[0].endswith('训练')
                   for row in report['completed'])
    row = next(row for row in report['running'] if row[0].startswith('B：'))
    assert row[1] == '已有与本次训练匹配的验收记录；平台终态本次未取到，待核对'


@pytest.mark.parametrize('case', ['confirmed', 'unconfirmed', 'changed_receipt', 'new_attempt', 'short_tail'])
def test_hourly_acceptance_omitted_from_truncated_batch(historical_acceptance, case):
    s, config, ledger, _, pilot, receipts = historical_acceptance
    s['tasks']['train_arm_b']['platform'] = {'phase': 'Succeeded'}
    job = s['tasks']['accept_arm_b']['rjob']
    if case == 'changed_receipt':
        Path(config['actions']['accept_arm_b']['completion']).write_text('{}')
    if case == 'new_attempt':
        s['tasks']['accept_arm_b_retry1'] = {'rjob': 'ws-new-acceptance', 'platform': {'phase': 'Pending'}}
    tail = bounded_stderr('ob.brainpp.cn "ws-clipped-job" not found',
                          not_found_line(s['tasks']['eval_arm_b_retry1']['rjob']))
    s['platform_query_error'] = {'returncode': 1, 'stderr': tail if case != 'short_tail' else tail[:-1]}
    original = json.loads(json.dumps(s))
    calls = []

    def confirm(name):
        calls.append(name)
        return None if case == 'unconfirmed' else {'job': name, 'result': 'NotFound'}

    projected, evidence = retained_success(s, config, ledger, NOW, confirm)
    report = make_report(projected, pilot, {}, NOW, receipts)
    completed = any(row[0].startswith('B：') and row[0].endswith('训练') for row in report['completed'])
    assert completed == (case == 'confirmed')
    assert calls == ([job] if case in ('confirmed', 'unconfirmed') else [])
    if completed:
        assert evidence['accept_arm_b']['direct_not_found'] == {'job': job, 'result': 'NotFound'}
        assert not any(row[0].startswith('B：') for row in report['running'])
    assert s == original


@pytest.mark.parametrize('case', ['collected', 'wrong_job', 'forbidden', 'mixed', 'running', 'timeout'])
def test_direct_lookup_requires_a_single_exact_notfound(monkeypatch, case):
    job = 'ws-pilot-accept-b'
    missing = not_found_line(job).encode()
    outputs = {'collected': (1, b'', missing), 'wrong_job': (1, b'', not_found_line('ws-other').encode()),
               'forbidden': (1, b'', b'Forbidden\n'), 'mixed': (1, b'', missing + b'Forbidden\n'),
               'running': (0, b'rjob/' + job.encode(), b'')}

    def run(argv, **kwargs):
        assert argv == ['brainctl', 'get', 'rjob', job, '-n', 'shai-core', '-o', 'name']
        if case == 'timeout':
            raise subprocess.TimeoutExpired(argv, kwargs['timeout'])
        return subprocess.CompletedProcess(argv, *outputs[case])

    monkeypatch.setattr(subprocess, 'run', run)
    evidence = lookup_missing_job(job)
    if case == 'collected':
        assert evidence['job'] == job and evidence['stderr_sha256'] == hashlib.sha256(missing).hexdigest()
    else:
        assert evidence is None


@pytest.mark.parametrize('case', ['new_train', 'new_accept', 'changed_receipt', 'wrong_arm',
                                 'missing_ledger', 'wrong_job', 'train_failed', 'accept_failed',
                                 'train_running', 'accept_pending', 'nonzero_exit'])
def test_history_hint_requires_the_current_attempt_and_unchanged_receipt(historical_acceptance, case):
    s, config, ledger, path, _, receipts = historical_acceptance
    if case == 'new_train':
        s['tasks']['train_arm_b_retry1'] = {**s['tasks']['train_arm_b'], 'rjob': 'new-job'}
    elif case == 'new_accept':
        s['tasks']['accept_arm_b_retry1'] = dict(s['tasks']['accept_arm_b'])
        config['actions']['accept_arm_b_retry1'] = dict(config['actions']['accept_arm_b'])
    elif case == 'changed_receipt':
        Path(config['actions']['accept_arm_b']['completion']).write_text('{"status":"changed"}')
    elif case == 'wrong_arm':
        s['tasks']['train_arm_b']['run_dir'] = '/new-run'
    elif case == 'missing_ledger':
        path.unlink()
    elif case == 'wrong_job':
        s['tasks']['accept_arm_b']['rjob'] = 'ws-another'
    elif case == 'nonzero_exit':
        s['tasks']['accept_arm_b']['client_exit'] = '143'
    else:
        role, phase = case.split('_')
        s['tasks'][role + '_arm_b']['platform'] = {'phase': phase.capitalize()}
    assert recorded_acceptances(s, config, ledger) == {}


def test_stale_history_remains_explicitly_stale(historical_acceptance):
    s, config, ledger, _, pilot, receipts = historical_acceptance
    s['observed_at'] = (NOW - dt.timedelta(seconds=301)).isoformat()
    history = recorded_acceptances(s, config, ledger)
    report = make_report(s, pilot, {}, NOW, receipts, history)
    row = next(row for row in report['running'] if row[0].startswith('B：'))
    assert row[1].startswith('状态观测已过期；上次：已有与本次训练匹配的验收记录')
    assert report['stale'] and report['rate_windows'] == {}


def test_publisher_keeps_history_separate_from_retained_terminal(historical_acceptance):
    s, config, ledger, _, pilot, _ = historical_acceptance
    root = ledger / 'run'
    root.mkdir()
    (root / 'terminal_ledger_v1').symlink_to(ledger, target_is_directory=True)
    (ledger / 'portal_src').mkdir()
    (ledger / 'portal_src/pilot_qwen35.json').write_text(json.dumps(pilot))
    (root / 'pilot_watch.latest.json').write_text(json.dumps(s))
    (root / 'pilot_watch.config.json').write_text(json.dumps(config))
    out = ledger / 'public'
    result = publish(root, out, NOW)
    record = json.loads((root / 'hourly_report.latest.json').read_text())
    assert list(record['recorded_acceptance_evidence']) == ['B_synth']
    assert record['retained_terminal_evidence'] == {}
    assert '已有与本次训练匹配的验收记录' in (out / result['file']).read_text()
    assert json.loads((root / 'pilot_watch.latest.json').read_text()) == s


def test_history_does_not_trust_an_unbound_in_memory_receipt(historical_acceptance):
    s, config, ledger, _, pilot, receipts = historical_acceptance
    s['tasks']['train_arm_b_retry1'] = {**s['tasks']['train_arm_b'],
                                       'rjob': 'new-job', 'run_dir': '/new-run'}
    receipts['b'].update(run_dir='/new-run', terminal_record={'rjob': 'new-job'})
    history = recorded_acceptances(s, config, ledger)
    assert history == {}
    report = make_report(s, pilot, {}, NOW, receipts, history)
    row = next(row for row in report['running'] if row[0].startswith('B：'))
    assert '已有与本次训练匹配' not in row[1]


@pytest.mark.parametrize('field', ['rjob', 'run_dir', 'train_name', 'accept_name', 'accept_job'])
def test_old_history_cannot_be_reused_with_new_attempt(historical_acceptance, field):
    s, config, ledger, _, pilot, receipts = historical_acceptance
    history = recorded_acceptances(s, config, ledger)
    assert history
    if field in ('rjob', 'run_dir'):
        s['tasks']['train_arm_b_retry1'] = {**s['tasks']['train_arm_b'], field: 'new'}
    elif field == 'train_name':
        s['tasks']['train_arm_b_retry1'] = dict(s['tasks']['train_arm_b'])
    elif field == 'accept_name':
        s['tasks']['accept_arm_b_retry1'] = dict(s['tasks']['accept_arm_b'])
    else:
        s['tasks']['accept_arm_b']['rjob'] = 'new'
    report = make_report(s, pilot, {}, NOW, receipts, history)
    row = next(row for row in report['running'] if row[0].startswith('B：'))
    assert '已有与本次训练匹配' not in row[1]


def test_replacing_completion_after_ledger_validation_rejects_history(historical_acceptance, monkeypatch):
    import pilot_hourly_report as module
    s, config, ledger, _, _, _ = historical_acceptance
    original = module.verified_terminal_record

    def replace_after_validation(*args):
        record = original(*args)
        if record:
            Path(config['actions']['accept_arm_b']['completion']).write_text('{"status":"changed"}')
        return record

    monkeypatch.setattr(module, 'verified_terminal_record', replace_after_validation)
    assert recorded_acceptances(s, config, ledger) == {}


def test_terminal_validation_uses_the_hashed_completion_bytes(historical_acceptance, monkeypatch):
    import pilot_hourly_report as module
    s, config, ledger, _, _, _ = historical_acceptance
    completion = Path(config['actions']['accept_arm_b']['completion'])
    original = module.file_sha

    def replace_after_hashing(path):
        digest = original(path)
        if Path(path) == completion:
            value = json.loads(completion.read_text())
            value['run_dir'] = '/replacement'
            completion.write_text(json.dumps(value))
        return digest

    monkeypatch.setattr(module, 'file_sha', replace_after_hashing)
    assert module.verified_terminal_record('accept_arm_b', s['tasks']['accept_arm_b'],
                                           config, ledger) is None


@pytest.mark.parametrize('replacement', ['new_training', 'missing', 'invalid_json'])
def test_publisher_rejects_receipt_replaced_after_retained_success(
        historical_acceptance, monkeypatch, replacement):
    import pilot_hourly_report as module
    s, config, ledger, _, pilot, _ = historical_acceptance
    train = s['tasks']['train_arm_b']
    train.update(platform={'phase': 'Succeeded'}, rjob='ws-new-train', run_dir='/new-run')
    acceptance = s['tasks']['accept_arm_b']
    job = acceptance['rjob']
    s['platform_query_error'] = {'returncode': 1, 'stderr':
        f'Error from server (NotFound): rjobs.rjob.brainpp.cn "{job}" not found\n'}
    root = ledger / 'run'
    root.mkdir()
    (root / 'terminal_ledger_v1').symlink_to(ledger, target_is_directory=True)
    (ledger / 'portal_src').mkdir()
    (ledger / 'portal_src/pilot_qwen35.json').write_text(json.dumps(pilot))
    (root / 'pilot_watch.latest.json').write_text(json.dumps(s))
    (root / 'pilot_watch.config.json').write_text(json.dumps(config))
    original = module.retained_success

    def replace_after_projection(*args):
        projected, evidence = original(*args)
        assert 'accept_arm_b' in evidence
        completion = Path(acceptance['completion_path'])
        if replacement == 'missing':
            completion.unlink()
        elif replacement == 'invalid_json':
            completion.write_text('{')
        else:
            completion.write_text(json.dumps({
                'status': 'training_accepted', 'arm': 'B_synth', 'run_dir': '/new-run',
                'terminal_record': {'rjob': 'ws-new-train'},
            }))
        return projected, evidence

    monkeypatch.setattr(module, 'retained_success', replace_after_projection)
    publish(root, ledger / 'public', NOW)
    report = json.loads((root / 'hourly_report.latest.json').read_text())
    assert not any(row[0].startswith('B：') and row[0].endswith('训练')
                   for row in report['completed'])
    assert 'accept_arm_b' not in report['retained_terminal_evidence']
    assert 'b' not in report['acceptance_sha256']
    assert report['recorded_acceptance_evidence'] == {}
    assert json.loads((root / 'pilot_watch.latest.json').read_text()) == s


def test_same_second_report_upgrade_preserves_both_archives(tmp_path, monkeypatch):
    import pilot_hourly_report as module
    root = tmp_path / 'run'
    root.mkdir()
    (tmp_path / 'portal_src').mkdir()
    (tmp_path / 'portal_src/pilot_qwen35.json').write_text('{}')
    (root / 'pilot_watch.latest.json').write_text(json.dumps(snapshot()))
    out = tmp_path / 'public'
    monkeypatch.setattr(module, 'REPORT_VERSION', 4)
    first = publish(root, out, NOW)
    old_bytes = (out / first['file']).read_bytes()
    monkeypatch.setattr(module, 'REPORT_VERSION', 5)
    second = publish(root, out, NOW)
    assert first['file'] != second['file']
    assert (out / first['file']).read_bytes() == old_bytes
    assert first['file'] in (out / second['file']).read_text()
    assert publish(root, out, NOW)['status'] == 'not_due'


def test_history_preserves_known_inference_progress(historical_acceptance):
    s, config, ledger, _, pilot, receipts = historical_acceptance
    evaluation = s['tasks']['eval_arm_b_retry1']
    evaluation.update(platform={'phase': 'Running'}, artifact_status=None,
                      progress={'0': {'stage': 'complete'}, '1': {'stage': 'recognizing'}})
    history = recorded_acceptances(s, config, ledger)
    report = make_report(s, pilot, {}, NOW, receipts, history)
    row = next(row for row in report['running'] if row[0].startswith('B：'))
    assert row[1].startswith('评测推理中；完成 1 / 8 个分片；已有与本次训练匹配')


@pytest.mark.parametrize('phase,exit_code', [('Failed', '0'), ('Stopped', '0'), (None, '143')])
def test_history_preserves_inference_failure_and_staleness(historical_acceptance, phase, exit_code):
    s, config, ledger, _, pilot, receipts = historical_acceptance
    s['tasks']['eval_arm_b_retry1'].update(platform={'phase': phase}, client_exit=exit_code)
    s['observed_at'] = (NOW - dt.timedelta(seconds=301)).isoformat()
    history = recorded_acceptances(s, config, ledger)
    assert history
    report = make_report(s, pilot, {}, NOW, receipts, history)
    row = next(row for row in report['running'] if row[0].startswith('B：'))
    assert row[1] == '状态观测已过期；上次：评测推理任务未成功，正在核查'
