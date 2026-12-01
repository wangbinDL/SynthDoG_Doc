"""Activate one prepared queue retry only after the old attempt is safely retired.

This is a one-shot control action, not a training launcher. Its binding pins the
reviewed files and exact old job identity. An interrupted activation fails closed
and leaves its evidence for inspection; it does not guess how to resume.
"""
import argparse
import copy
import datetime
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def merged_actions(config, patch):
    """Keep unrelated live edits, and reject drift in the actions being changed."""
    result = copy.deepcopy(config)
    actions = result['actions']
    for name, expected in patch['expected_existing_actions'].items():
        if actions.get(name) != expected:
            raise ValueError('existing action changed: ' + name)
    for name in patch['new_actions']:
        if name in actions:
            raise ValueError('retry action already exists: ' + name)
    if not set(patch['replace_actions']).issubset(patch['expected_existing_actions']):
        raise ValueError('replacement lacks an expected old action')
    if set(patch['replace_actions']) & set(patch['new_actions']):
        raise ValueError('new and replacement action names overlap')
    actions.update(patch['new_actions'])
    actions.update(patch['replace_actions'])
    return result


def inspect_old(binding):
    name, namespace = binding['old_job'], binding['namespace']
    job = json.loads(subprocess.run(
        ['brainctl', 'get', 'rjob', name, '-n', namespace, '-o', 'json'],
        capture_output=True, text=True, check=True, timeout=25).stdout)
    replicas = json.loads(subprocess.run(
        ['brainctl', 'get', 'replica', '-n', namespace, '-o', 'json',
         '-l', 'rjob.brainpp.cn/rjob-name=' + name],
        capture_output=True, text=True, check=True, timeout=25).stdout)
    meta = job['metadata']
    if (meta['name'] != name or meta['uid'] != binding['old_job_uid'] or
            meta['labels']['kubebrain.brainpp.cn/creator'] != binding['owner'] or
            meta['annotations']['workspace.brainpp.cn/command'] !=
            'bash ' + str(Path(binding['old_run']) / 'run.sh')):
        raise ValueError('old job identity changed')
    if replicas.get('items') != [] or (Path(binding['old_run']) / 'train.rank0.log').exists():
        raise ValueError('old attempt may have started; manual inspection required')
    state = job['status']
    if state.get('phase') not in ('Pending', 'Failed', 'Stopped'):
        raise ValueError('old attempt is not an unstarted queue request')
    workers = state.get('taskStatuses', {})
    if 'worker' not in workers or any(v.get('active') or v.get('succeeded') for v in workers.values()):
        raise ValueError('old worker status is missing or indicates training')
    return state


def ensure_released(binding):
    state = inspect_old(binding)
    stop = None
    if state['phase'] == 'Pending':
        command = ['brainctl', 'stop', 'rjobs/' + binding['old_job'],
                   '-n', binding['namespace'], '--reason', 'experiment_deprecated']
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        stop = dict(command=command, returncode=result.returncode,
                    stdout=result.stdout, stderr=result.stderr)
        write_new(binding['stop_record'], stop)
    deadline = time.monotonic() + 60
    while True:
        state = inspect_old(binding)
        if (state['phase'] in ('Failed', 'Stopped') and
                not any(v.get('pending') or v.get('active')
                        for v in state['taskStatuses'].values())):
            return {'status': 'old_request_released', 'rjob': binding['old_job'],
                    'uid': binding['old_job_uid'], 'platform': state, 'replicas': [],
                    'stop_command': stop}
        if time.monotonic() >= deadline:
            raise ValueError('old request release was not confirmed; no retry registered')
        time.sleep(2)


def activate(binding):
    root = Path(binding['root'])
    if binding['status'] != 'queue_retry_activation_bound':
        raise ValueError('activation binding is not ready')
    for path, expected in binding['files'].items():
        if sha(path) != expected:
            raise ValueError('bound file changed: ' + path)
    if read(binding['code_review'])['status'] != 'queue_activation_reviewed':
        raise ValueError('activation code review is missing')
    with (root / 'queue_retry_activation.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if int(Path(binding['client_exit']).read_text()) == 0:
            raise ValueError('successful training must not be replaced')
        log = Path(binding['client_log']).read_text(errors='replace')
        if 'timeout waiting for pod' not in log.lower():
            raise ValueError('client exit was not an explicit queue timeout')
        patch = read(binding['patch'])
        config_path = root / 'pilot_watch.config.json'
        with (root / 'pilot_watch.config.edit.lock').open('a+') as config_lock:
            fcntl.flock(config_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            before = read(config_path)
            after = merged_actions(before, patch)
            state = read(root / 'pilot_watch.actions.json')
            protected = set(patch['new_actions']) | set(patch['replace_actions'])
            if protected & set(state):
                raise ValueError('retry or downstream action already attempted')
            if any(Path(path).exists() for path in binding['must_be_absent']):
                raise ValueError('a recovery or downstream artifact already exists')
            inspect_old(binding)
            intent = {'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      'status': 'activation_started', 'old_job': binding['old_job'],
                      'config_sha256_before': sha(config_path)}
            write_new(binding['intent'], intent)
            subprocess.run([sys.executable, binding['retirement_script']], check=True, timeout=150)
            retirement = read(binding['retirement'])
            if (retirement['status'] != 'client_timeout_entry_retired' or
                    retirement['old_job'] != binding['old_job'] or
                    retirement['old_run'] != binding['old_run'] or
                    sha(retirement['retired_entry']) != retirement['retired_entry_sha256'] or
                    sha(retirement['backup']) != retirement['backup_sha256']):
                raise ValueError('retirement evidence does not match the old attempt')
            release = ensure_released(binding)
            write_new(binding['release'], release)
            # Do not silently overwrite a concurrent edit that ignored our lock.
            if sha(config_path) != intent['config_sha256_before']:
                raise ValueError('live configuration changed during retirement')
            closure = {'status': 'queue_recovery_review_closed',
                       'at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       'retirement_sha256': sha(binding['retirement']),
                       'release_sha256': sha(binding['release']),
                       'preparation_sha256': sha(binding['preparation']),
                       'patch_sha256': sha(binding['patch']),
                       'code_review_sha256': sha(binding['code_review']),
                       'scope': 'Queue recovery only; training and checkpoint acceptance still required.'}
            write_new(binding['closure'], closure)
            write_new(binding['backup_config'], before)
            temporary = config_path.with_suffix('.activation.tmp')
            write_new(temporary, after)
            temporary.replace(config_path)
            record = {'status': 'queue_retry_registered', 'at': closure['at'],
                      'old_job': binding['old_job'], 'config_sha256': sha(config_path),
                      'closure_sha256': sha(binding['closure']),
                      'new_actions': sorted(patch['new_actions']),
                      'replaced_actions': sorted(patch['replace_actions']),
                      'unrelated_actions_preserved': True}
            write_new(binding['registration'], record)
            return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--binding-sha256', required=True)
    args = parser.parse_args()
    if sha(args.binding) != args.binding_sha256:
        raise ValueError('activation binding changed after registration')
    print(json.dumps(activate(read(args.binding)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
