"""Exercise the actual shell-embedded Python admission blocks without launching work."""
import contextlib
import hashlib
import io
import json
import os
import re
import sys
from pathlib import Path

import pytest

SOURCE = Path(os.environ.get('SDD_TEST_SOURCE_ROOT', Path(__file__).resolve().parent))


def code(name):
    source = (SOURCE / name).read_text()
    block = re.search(r"<<'PY'\n(.*?)\nPY", source, re.S).group(1)
    if name == 'worker.sh':
        # Stop after identity selection; full JFS hashes and GPU inference are
        # unchanged and are outside this deliberately local regression test.
        block = block.split("integrity=accepted['checkpoint_integrity']", 1)[0]
    return compile(block, name, 'exec')


@pytest.fixture
def receipt(tmp_path):
    path = tmp_path / 'training/arm-a/accepted.json'
    path.parent.mkdir(parents=True)
    record = {'status': 'training_accepted', 'arm': 'A_real_synth', 'checkpoint': '/old-checkpoint'}
    content = json.dumps(record).encode()
    path.write_bytes(content)
    logs = tmp_path / 'logs'
    logs.mkdir()
    return tmp_path, path, logs, content


def execute(name, receipt, monkeypatch, digest=None):
    root, _, logs, content = receipt
    value = str(logs) if name == 'launch.sh' else (digest or hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(sys, 'argv', ['test', str(root), 'a', value])
    namespace = {}
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(code(name), namespace)
    return namespace, output.getvalue().strip()


@pytest.mark.parametrize('name', ['launch.sh', 'worker.sh'])
def test_replacement_after_read_cannot_mix_checkpoint_and_digest(receipt, monkeypatch, name):
    _, path, logs, content = receipt
    replacement = json.dumps({'status': 'training_accepted', 'arm': 'B_synth',
                              'checkpoint': '/new-checkpoint'}).encode()
    original_bytes, original_text = Path.read_bytes, Path.read_text
    swapped = []

    def wrap(original):
        def read(target, *args, **kwargs):
            value = original(target, *args, **kwargs)
            if target == path and not swapped:
                target.write_bytes(replacement)
                swapped.append(True)
            return value
        return read

    monkeypatch.setattr(Path, 'read_bytes', wrap(original_bytes))
    monkeypatch.setattr(Path, 'read_text', wrap(original_text))
    namespace, output = execute(name, receipt, monkeypatch)
    assert swapped
    if name == 'launch.sh':
        intent = json.loads((logs / 'inference.intent.json').read_text())
        assert intent['checkpoint'] == '/old-checkpoint'
        assert intent['acceptance_sha256'] == output == hashlib.sha256(content).hexdigest()
    else:
        assert namespace['accepted']['arm'] == 'A_real_synth'
        assert str(namespace['checkpoint']) == '/old-checkpoint'


def test_worker_checks_arm_even_with_a_matching_digest(receipt, monkeypatch):
    root, path, logs, _ = receipt
    content = json.dumps({'status': 'training_accepted', 'arm': 'B_synth',
                          'checkpoint': '/wrong-arm'}).encode()
    path.write_bytes(content)
    with pytest.raises(ValueError, match='another arm'):
        execute('worker.sh', (root, path, logs, content), monkeypatch)


def test_worker_rejects_a_changed_receipt_before_checkpoint_selection(receipt, monkeypatch):
    with pytest.raises(ValueError, match='changed'):
        execute('worker.sh', receipt, monkeypatch, digest='0' * 64)


@pytest.mark.parametrize('name', ['launch.sh', 'worker.sh'])
def test_unaccepted_training_never_passes_admission(receipt, monkeypatch, name):
    root, path, logs, _ = receipt
    content = json.dumps({'status': 'pending', 'arm': 'A_real_synth',
                          'checkpoint': '/unfinished'}).encode()
    path.write_bytes(content)
    with pytest.raises(ValueError, match='acceptance'):
        execute(name, (root, path, logs, content), monkeypatch)
