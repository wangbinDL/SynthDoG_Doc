"""The post-queue guard must detect changed bytes without touching the trainer."""
import hashlib
import fcntl
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_verified_sft import acquire_producer_lock, flag, verify_rank_files  # noqa: E402


def test_shared_producer_lock_has_read_access_for_nfs(tmp_path):
    with acquire_producer_lock(tmp_path / 'producer.lock') as stream:
        access = fcntl.fcntl(stream.fileno(), fcntl.F_GETFL) & os.O_ACCMODE
        assert access == os.O_RDWR
        assert os.get_inheritable(stream.fileno())


def test_distributed_hash_checks_cover_each_file_exactly_once(tmp_path):
    files = []
    for index in range(16):
        path = tmp_path / f'{index:02d}.parquet'
        content = f'image payload {index}'.encode()
        path.write_bytes(content)
        files.append({'path': path.name, 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()})
    checked = [item['path'] for rank in range(8) for item in verify_rank_files(tmp_path, files, rank, 8)]
    assert len(checked) == len(set(checked)) == 16
    assert sorted(checked) == [item['path'] for item in files]
    # Equal byte length and unchanged filename must not hide a modified input.
    (tmp_path / files[0]['path']).write_bytes(b'X' * files[0]['bytes'])
    with pytest.raises(ValueError, match='bytes changed after CPU verification'):
        verify_rank_files(tmp_path, files, 0, 8)


def test_training_argument_cannot_be_silently_overridden():
    assert flag(['--model', 'original', '--max_steps', '798'], '--max_steps') == '798'
    with pytest.raises(ValueError, match='exactly one'):
        flag(['--max_steps', '798', '--max_steps', '2'], '--max_steps')


def test_entry_handoff_preserves_spawn_worker_main_module(tmp_path):
    # This probe behaves like a trainer spawning a DataLoader worker. A runpy
    # handoff would make its worker function unpicklable as __main__.worker.
    (tmp_path / 'pilot_sft.py').write_text('''
import multiprocessing
import sys
import fcntl
import os

def worker(queue):
    queue.put((__name__, sys.argv[1:]))

if __name__ == '__main__':
    lock = open(os.environ['SDD_TEST_LOCK'], 'a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise RuntimeError('producer lock was lost across exec')
    context = multiprocessing.get_context('spawn')
    queue = context.Queue()
    child = context.Process(target=worker, args=(queue,))
    child.start()
    name, args = queue.get(timeout=10)
    child.join(10)
    if child.exitcode != 0 or name != '__mp_main__' or args != ['--identity', 'probe']:
        raise RuntimeError((child.exitcode, name, args))
    print('SPAWN_ENTRY_VERIFIED')
''')
    scripts = Path(__file__).resolve().parents[1] / 'scripts'
    lock_path = tmp_path / 'producer.lock'
    result = subprocess.run(
        [sys.executable, '-c',
         "import os; from pilot_verified_sft import enter_trainer, acquire_producer_lock; "
         "lock = acquire_producer_lock(os.environ['SDD_TEST_LOCK']); "
         "enter_trainer(['--identity', 'probe'])"],
        cwd=tmp_path, env={**os.environ, 'PYTHONPATH': str(tmp_path) + os.pathsep + str(scripts),
                           'SDD_TEST_LOCK': str(lock_path)},
        text=True, capture_output=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert 'SPAWN_ENTRY_VERIFIED' in result.stdout
    with lock_path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
