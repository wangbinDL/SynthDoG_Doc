"""Recheck pinned training inputs on all ranks, then enter unchanged pilot SFT.

The CPU verifier proves selection/label integrity. This entry checks the same
bytes again after GPU queueing, before any optimizer can run. Ranks split the
hashing work; torchrun terminates the run if any rank fails a check.
"""
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

_PRODUCER_LOCK = None


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pinned_json(path, expected):
    if file_sha(path) != expected:
        raise ValueError(f'input evidence hash changed: {path}')
    return json.loads(Path(path).read_text())


def flag(argv, name):
    matches = [i for i, value in enumerate(argv) if value == name or value.startswith(name + '=')]
    if len(matches) != 1:
        raise ValueError(f'exactly one {name} is required')
    index = matches[0]
    if '=' in argv[index]:
        return argv[index].split('=', 1)[1]
    if index + 1 == len(argv):
        raise ValueError(f'missing value for {name}')
    return argv[index + 1]


def validate_argument_population(argv, required):
    # Logging/checkpoint cadence is recorded separately and does not alter the
    # frozen data recipe. All remaining options must be in the training contract.
    allowed = set(required) | {'--output_dir', '--logging_steps', '--save_steps',
                               '--save_total_limit', '--report_to', '--logging_dir'}
    index, observed = 0, set()
    while index < len(argv):
        token = argv[index]
        name = token.split('=', 1)[0]
        if not token.startswith('--') or name not in allowed or name in observed:
            raise ValueError(f'unregistered or duplicate training argument: {name}')
        observed.add(name)
        if '=' in token:
            if not token.split('=', 1)[1]:
                raise ValueError(f'missing training argument value: {name}')
            index += 1
        else:
            if index + 1 == len(argv) or argv[index + 1].startswith('--'):
                raise ValueError(f'missing training argument value: {name}')
            index += 2


def verify_rank_files(root, files, rank, world):
    if not 0 <= rank < world or len(files) % world:
        raise ValueError('invalid rank/file partition')
    checked = []
    for item in files[rank::world]:
        path = Path(root) / item['path']
        before = path.stat()
        if before.st_size != item['bytes'] or file_sha(path) != item['sha256']:
            raise ValueError(f'training input bytes changed after CPU verification: {path}')
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'input changed while hashing: {path}')
        checked.append({'path': item['path'], 'sha256': item['sha256'], 'bytes': item['bytes']})
        print('SDD_INPUT_FILE_VERIFIED', rank, item['path'], flush=True)
    return checked


def enter_trainer(argv):
    # Spawned DataLoader workers must import pilot_sft as the real main module.
    # Executing it with runpy would leave this guard in sys.modules['__main__'].
    os.execv(sys.executable, [sys.executable, '-m', 'pilot_sft', *argv])


def acquire_producer_lock(path):
    # NFS implements a shared flock as a read lock. A write-only append
    # descriptor works on some local filesystems but fails with EBADF on NFS.
    stream = Path(path).open('a+')  # noqa: SIM115 - lock must survive exec
    try:
        fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        os.set_inheritable(stream.fileno(), True)
    except BaseException:
        stream.close()
        raise
    return stream


def preflight(argv):
    global _PRODUCER_LOCK
    if not os.path.ismount('/mnt/wangbin02-jfs'):
        raise ValueError('JFS is not mounted')
    ready_path = Path(os.environ['SDD_TRAINING_READY']).resolve()
    ready_sha = os.environ['SDD_TRAINING_READY_SHA256']
    ready = pinned_json(ready_path, ready_sha)
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    if ready['status'] != 'training_ready' or world != ready['world_size']:
        raise ValueError('verified training topology is not ready')
    # Both recorded recipe worker launchers take this same lock exclusively.
    # Keep the shared descriptor across exec until each trainer rank exits.
    _PRODUCER_LOCK = acquire_producer_lock(ready['producer_writer_lock'])
    runtime = Path(__file__).resolve().parent
    runtime_names = {'pilot_verified_sft.py', 'pilot_sft.py', 'sab_sft.py'}
    resume = None
    if os.environ.get('SDD_RESUME_SPEC'):
        from pilot_resume import load_spec
        resume = load_spec()
        runtime_names.add('pilot_resume.py')
    if set(ready['runtime_files']) != runtime_names:
        raise ValueError('all training entry files must be pinned')
    for name, expected in ready['runtime_files'].items():
        if file_sha(runtime / name) != expected:
            raise ValueError(f'frozen training runtime changed: {name}')
    manifest_path = Path(os.environ['SDD_RECIPE_MANIFEST']).resolve()
    if manifest_path != Path(ready['recipe_manifest']).resolve():
        raise ValueError('unexpected recipe manifest path')
    manifest = pinned_json(manifest_path, ready['recipe_manifest_sha256'])
    verified = pinned_json(ready['recipe_verification'], ready['recipe_verification_sha256'])
    if (manifest['status'] != 'frozen' or verified['status'] != 'recipe_files_verified' or
            verified['recipe_manifest_sha256'] != ready['recipe_manifest_sha256'] or
            verified['plan_sha256'] != manifest['database_sha256']):
        raise ValueError('CPU verification does not bind this frozen dataset')
    canary = pinned_json(ready['long_canary_acceptance'], ready['long_canary_acceptance_sha256'])
    if canary['status'] != 'long_canary_accepted' or canary['world_size'] != world:
        raise ValueError('long-sequence training acceptance is missing')
    arm = os.environ['SDD_RECIPE_ARM']
    recipe = manifest['arms'][arm]
    if any(value.startswith('--resume') for value in argv) and not resume:
        raise ValueError('this experiment starts from the original model; resume is not reconciled')
    if world not in (8, 16, 32, 64) or recipe['training_rows'] % 256:
        raise ValueError('unsupported pilot training budget')
    required = dict(ready['training_flags'], **{
        '--model': ready['model']['model'], '--max_steps': str(recipe['optimizer_steps']),
        '--per_device_train_batch_size': '1', '--gradient_accumulation_steps': str(256 // world),
        '--dataset': str(manifest_path.parent / arm / 'part-0000.parquet')})
    if resume:
        if (resume['recipe_manifest_sha256'] != ready['recipe_manifest_sha256'] or
                resume['max_steps'] != recipe['optimizer_steps'] or
                ready.get('resume_spec_sha256') != resume['_spec_sha256']):
            raise ValueError('resume and verified training contract disagree')
        required.update({'--resume_from_checkpoint': resume['checkpoint'],
                         '--resume_only_model': 'false', '--ignore_data_skip': 'false',
                         '--load_args': 'false'})
    validate_argument_population(argv, required)
    for name, expected in required.items():
        if flag(argv, name) != str(expected):
            raise ValueError(f'training argument differs from verified contract: {name}')
    folder = manifest_path.parent / arm
    if (os.environ['SAB_SHARD_DIR'] != str(folder) or
            os.environ['SAB_TRAIN_BASENAME'] != 'part-0000.parquet' or
            list(folder.glob('*.jsonl'))):
        raise ValueError('streaming source differs from frozen Parquet recipe')
    files = sorted(recipe['files'], key=lambda item: item['path'])
    expected_paths = [f'{arm}/part-{index:04d}.parquet' for index in range(128)]
    observed_paths = sorted(str(path.relative_to(manifest_path.parent)) for path in folder.glob('*.parquet'))
    if [item['path'] for item in files] != expected_paths or observed_paths != expected_paths:
        raise ValueError('training file population changed after verification')
    checked = verify_rank_files(manifest_path.parent, files, rank, world)
    resume_checked = None
    if resume:
        from pilot_resume import verify_checkpoint_partition
        resume_checked = verify_checkpoint_partition(resume, rank)
    model_files = sorted(ready['model']['files'].items())
    model_checked = {}
    for name, expected in model_files[rank::world]:
        if file_sha(Path(ready['model']['model']) / name) != expected:
            raise ValueError(f'original model bytes changed: {name}')
        model_checked[name] = expected
    output = Path(flag(argv, '--output_dir')).resolve()
    if not output.is_relative_to(Path(ready['checkpoint_root']).resolve()):
        raise ValueError('checkpoint output must remain under the pinned JFS root')
    output.mkdir(parents=True, exist_ok=True)
    report = {'status': 'rank_inputs_verified', 'rank': rank, 'world_size': world,
              'training_ready_sha256': ready_sha, 'recipe_manifest_sha256': ready['recipe_manifest_sha256'],
              'recipe_verification_sha256': ready['recipe_verification_sha256'], 'arm': arm,
              'files': checked, 'model_files': model_checked, 'time': time.time()}
    if resume:
        report.update({'resume_spec_sha256': resume['_spec_sha256'],
                       'resume_checkpoint_files': resume_checked, 'resume_step': resume['step']})
    path = output / f'input_guard.rank{rank}.json'
    if path.exists():
        raise ValueError('preflight evidence already exists; do not resume this run implicitly')
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2))
    temporary.replace(path)
    print('SDD_INPUT_GUARD_COMPLETE', rank, len(checked), flush=True)


if __name__ == '__main__':
    preflight(sys.argv[1:])
    enter_trainer(sys.argv[1:])
