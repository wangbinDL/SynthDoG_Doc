"""Queue recovery must neither replace started training nor overwrite live edits."""
import copy
import fcntl
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import activate_queue_retry as retry  # noqa: E402


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    root, run = tmp_path / 'control', tmp_path / 'old-run'
    root.mkdir()
    run.mkdir()
    (run / 'run.sh').write_text('original training entry')
    old = {'command': ['train', 'original']}
    accept = {'command': ['accept', 'original']}
    config = {'actions': {'train_a': old, 'accept_a': accept,
                          'eval_b': {'wait': '24h'}}, 'portal_refresh': {'seconds': 180}}
    patch = {'expected_existing_actions': {'train_a': old, 'accept_a': accept},
             'new_actions': {'train_a_retry1': {'command': ['train', 'retry1']}},
             'replace_actions': {'accept_a': {'command': ['accept', 'retry1']}}}
    for name, value in [('pilot_watch.config.json', config), ('pilot_watch.actions.json',
                         {'train_a': {'state': 'submitted'}}), ('patch.json', patch),
                        ('preparation.json', {'status': 'formal_launches_verified'}),
                        ('review.json', {'status': 'queue_activation_reviewed'})]:
        (root / name).write_text(json.dumps(value))
    (root / 'client.exit').write_text('1')
    (root / 'client.log').write_text('timeout waiting for pod after4h0m0s')
    (root / 'retire.py').write_text('# reviewed retirement script')
    binding = {'status': 'queue_retry_activation_bound', 'root': str(root),
               'old_job': 'old-job', 'old_job_uid': 'old-uid', 'namespace': 'test-ns',
               'owner': 'owner', 'old_run': str(run),
               'files': {str(root / name): retry.sha(root / name) for name in
                         ['patch.json', 'preparation.json', 'review.json', 'retire.py']}}
    names = {'client_exit': 'client.exit', 'client_log': 'client.log',
             'retirement_script': 'retire.py', 'code_review': 'review.json',
             'patch': 'patch.json', 'preparation': 'preparation.json',
             'intent': 'activation.intent.json', 'retirement': 'retired.json',
             'release': 'release.json', 'stop_record': 'stop.json',
             'closure': 'closure.json', 'backup_config': 'before.json',
             'registration': 'registered.json'}
    binding.update({key: str(root / name) for key, name in names.items()})
    binding['must_be_absent'] = [binding[key] for key in
                                ['retirement', 'release', 'closure', 'registration']]
    job = {'metadata': {'name': 'old-job', 'uid': 'old-uid',
                        'labels': {'kubebrain.brainpp.cn/creator': 'owner'},
                        'annotations': {'workspace.brainpp.cn/command':
                                        'bash ' + str(run / 'run.sh')}},
           'status': {'phase': 'Pending', 'taskStatuses': {'worker': {}}}}
    context = SimpleNamespace(root=root, run=run, binding=binding, config=config,
                              patch=patch, job=job, replicas=[], calls=[], stop_works=True,
                              after_retire=None)

    def execute(argv, **_kwargs):
        context.calls.append(argv)
        if argv[:3] == ['brainctl', 'get', 'rjob']:
            assert argv[3] == 'old-job'
            return SimpleNamespace(stdout=json.dumps(context.job), returncode=0)
        if argv[:3] == ['brainctl', 'get', 'replica']:
            assert argv[-1] == 'rjob.brainpp.cn/rjob-name=old-job'
            return SimpleNamespace(stdout=json.dumps({'items': context.replicas}), returncode=0)
        if argv[:2] == ['brainctl', 'stop']:
            assert argv[2] == 'rjobs/old-job'
            if context.stop_works:
                context.job['status']['phase'] = 'Stopped'
            return SimpleNamespace(returncode=0, stdout='stopped', stderr='')
        assert argv == [sys.executable, binding['retirement_script']]
        backup = run / 'before.sh'
        backup.write_bytes((run / 'run.sh').read_bytes())
        (run / 'run.sh').write_text('#!/bin/bash\nexit 0\n')
        proof = {'status': 'client_timeout_entry_retired', 'old_job': 'old-job',
                 'old_run': str(run), 'backup': str(backup), 'backup_sha256': retry.sha(backup),
                 'retired_entry': str(run / 'run.sh'),
                 'retired_entry_sha256': retry.sha(run / 'run.sh')}
        Path(binding['retirement']).write_text(json.dumps(proof))
        if context.after_retire:
            context.after_retire()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(retry.subprocess, 'run', execute)
    return context


def test_timeout_recovery_releases_exact_old_job_and_keeps_unrelated_edits(scenario):
    s = scenario
    changed = copy.deepcopy(s.config)
    changed['actions']['eval_b']['wait'] = '36h'
    changed['actions']['new_unrelated_action'] = {'command': ['unchanged']}
    (s.root / 'pilot_watch.config.json').write_text(json.dumps(changed))
    result = retry.activate(s.binding)
    actual = retry.read(s.root / 'pilot_watch.config.json')
    assert result['status'] == 'queue_retry_registered'
    assert actual['actions']['eval_b']['wait'] == '36h'
    assert actual['actions']['new_unrelated_action'] == {'command': ['unchanged']}
    assert actual['portal_refresh'] == changed['portal_refresh']
    assert actual['actions']['train_a'] == changed['actions']['train_a']
    assert actual['actions']['accept_a']['command'] == ['accept', 'retry1']
    assert retry.read(s.binding['release'])['platform']['phase'] == 'Stopped'
    assert retry.read(s.binding['backup_config']) == changed
    calls = list(s.calls)
    with pytest.raises(ValueError):
        retry.activate(s.binding)
    assert s.calls == calls  # A second activation neither stops nor submits anything.


@pytest.mark.parametrize('case', ['success', 'not_timeout', 'changed_file', 'accept_started',
                                 'changed_action', 'training_log', 'running', 'replica', 'uid'])
def test_ineligible_attempts_leave_the_old_entry_and_live_config_untouched(scenario, case):
    s = scenario
    if case == 'success':
        Path(s.binding['client_exit']).write_text('0')
    elif case == 'not_timeout':
        Path(s.binding['client_log']).write_text('training failed')
    elif case == 'changed_file':
        Path(s.binding['retirement_script']).write_text('changed executable')
    elif case == 'accept_started':
        (s.root / 'pilot_watch.actions.json').write_text(json.dumps({'accept_a': {'state': 'submitted'}}))
    elif case == 'changed_action':
        config = retry.read(s.root / 'pilot_watch.config.json')
        config['actions']['accept_a']['command'] = ['changed']
        (s.root / 'pilot_watch.config.json').write_text(json.dumps(config))
    elif case == 'training_log':
        (s.run / 'train.rank0.log').write_text('first training step')
    elif case == 'running':
        s.job['status']['phase'] = 'Running'
    elif case == 'replica':
        s.replicas = [{'status': {'phase': 'Starting'}}]
    elif case == 'uid':
        s.job['metadata']['uid'] = 'someone-elses-job'
    before = (s.root / 'pilot_watch.config.json').read_bytes()
    with pytest.raises(ValueError):
        retry.activate(s.binding)
    assert (s.run / 'run.sh').read_text() == 'original training entry'
    assert (s.root / 'pilot_watch.config.json').read_bytes() == before
    assert not Path(s.binding['intent']).exists()


def test_release_timeout_keeps_evidence_and_never_registers_a_second_job(scenario, monkeypatch):
    s = scenario
    s.stop_works = False
    times = iter([0, 61])
    monkeypatch.setattr(retry.time, 'monotonic', lambda: next(times))
    with pytest.raises(ValueError, match='release was not confirmed'):
        retry.activate(s.binding)
    assert Path(s.binding['retirement']).exists()
    assert Path(s.binding['intent']).exists()
    assert not Path(s.binding['closure']).exists()
    assert retry.read(s.root / 'pilot_watch.config.json') == s.config
    calls = list(s.calls)
    with pytest.raises(ValueError, match='artifact already exists'):
        retry.activate(s.binding)
    assert s.calls == calls  # An interrupted activation requires inspection.


def test_other_config_writer_excludes_activation(scenario):
    with (scenario.root / 'pilot_watch.config.edit.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            retry.activate(scenario.binding)
    assert not scenario.calls
    assert not Path(scenario.binding['intent']).exists()


def test_failed_with_pending_worker_is_not_a_release(scenario, monkeypatch):
    s = scenario
    s.job['status'] = {'phase': 'Failed', 'taskStatuses': {'worker': {'pending': 1}}}
    times = iter([0, 61])
    monkeypatch.setattr(retry.time, 'monotonic', lambda: next(times))
    with pytest.raises(ValueError, match='release was not confirmed'):
        retry.activate(s.binding)
    assert not any(argv[:2] == ['brainctl', 'stop'] for argv in s.calls)
    assert not Path(s.binding['registration']).exists()


def test_edit_during_retirement_is_preserved_and_blocks_registration(scenario):
    s = scenario

    def outside_edit():
        changed = retry.read(s.root / 'pilot_watch.config.json')
        changed['actions']['eval_b']['wait'] = '48h'
        (s.root / 'pilot_watch.config.json').write_text(json.dumps(changed))

    s.after_retire = outside_edit
    with pytest.raises(ValueError, match='changed during retirement'):
        retry.activate(s.binding)
    actual = retry.read(s.root / 'pilot_watch.config.json')
    assert actual['actions']['eval_b']['wait'] == '48h'
    assert 'train_a_retry1' not in actual['actions']
    assert not Path(s.binding['closure']).exists()
