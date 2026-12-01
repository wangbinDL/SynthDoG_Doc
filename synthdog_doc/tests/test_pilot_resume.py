"""A resumed ledger must inherit actual records and reject false prefixes."""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from pilot_resume import (  # noqa: E402
    file_sha,
    load_spec,
    restore_prefix,
    verify_checkpoint_partition,
)
from pilot_sft import TrainingLedger  # noqa: E402


def fixture(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint-1'
    checkpoint.mkdir()
    (checkpoint / 'trainer_state.json').write_text(json.dumps({'global_step': 1, 'max_steps': 2}))
    report = {'status': 'checkpoint_payloads_read_and_states_loadable', 'checkpoint': str(checkpoint),
              'world_size': 16, 'step': 1, 'files': {
                  'trainer_state.json': {'bytes': (checkpoint / 'trainer_state.json').stat().st_size,
                                         'sha256': file_sha(checkpoint / 'trainer_state.json')}}}
    cp_report = tmp_path / 'checkpoint.json'
    cp_report.write_text(json.dumps(report))
    ranks = []
    for rank in range(16):
        path = tmp_path / f'prefix-{rank}.gz'
        lines = b''.join((json.dumps({'id': f'{rank}/{i}', 'task': 'markdown', 'repeat': False,
                                     'supervised_tokens': 7}) + '\n').encode() for i in range(16))
        with gzip.open(path, 'wb') as stream:
            stream.write(lines)
        ranks.append({'rank': rank, 'rows': 16, 'prefix_file': str(path),
                      'prefix_file_sha256': file_sha(path),
                      'prefix_sha256': hashlib.sha256(lines).hexdigest(),
                      'next_optimizer_ids': [f'{rank}/{i}' for i in range(16, 32)]})
    prefix_report = tmp_path / 'prefix.json'
    prefix_report.write_text(json.dumps({'status': 'prefix_sequence_verified', 'world_size': 16,
                                        'checkpoint_step': 1, 'rows': 256, 'ranks': ranks,
                                        'recipe_manifest_sha256': 'recipe'}))
    spec = {'schema': 1, 'status': 'resume_ready', 'checkpoint': str(checkpoint), 'world_size': 16,
            'step': 1, 'max_steps': 2, 'recipe_manifest_sha256': 'recipe',
            'prefix_report': str(prefix_report), 'prefix_report_sha256': file_sha(prefix_report),
            'checkpoint_report': str(cp_report), 'checkpoint_report_sha256': file_sha(cp_report)}
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    monkeypatch.setenv('SDD_RESUME_SPEC', str(path))
    monkeypatch.setenv('SDD_RESUME_SPEC_SHA256', file_sha(path))
    monkeypatch.setenv('WORLD_SIZE', '16')
    return path


def test_restored_prefix_is_original_consumption_and_cannot_be_retrained(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    spec = load_spec()
    ledger = TrainingLedger(tmp_path / 'ledger', 0, 32)
    restore_prefix(ledger, spec)
    assert ledger.rows == 16
    assert len(ledger.seen) == 16 and ledger.supervised_tokens == 112
    with pytest.raises(ValueError, match='repeated training occurrence'):
        ledger.record([{'occurrence_id': '0/0', 'element': 'markdown', 'is_tail_repeat': False}], 7)
    for i in range(16, 32):
        ledger.record([{'occurrence_id': f'0/{i}', 'element': 'markdown', 'is_tail_repeat': False}], 9)
    result = ledger.finish(2, 2)
    assert result['inherited_rows'] == result['new_rows'] == 16
    assert result['rows'] == 32 and result['supervised_tokens'] == 256


def test_checkpoint_cannot_change_after_audit(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    spec = load_spec()
    assert verify_checkpoint_partition(spec, 0) == ['trainer_state.json']
    (Path(spec['checkpoint']) / 'trainer_state.json').write_text('{}')
    with pytest.raises(ValueError, match='checkpoint changed'):
        verify_checkpoint_partition(spec, 0)


def test_world_and_evidence_are_pinned(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    monkeypatch.setenv('WORLD_SIZE', '32')
    with pytest.raises(ValueError, match='world size'):
        load_spec()
    monkeypatch.setenv('WORLD_SIZE', '16')
    path.write_text(path.read_text() + '\n')
    with pytest.raises(ValueError, match='evidence changed'):
        load_spec()


def test_corrupted_or_truncated_prefix_is_rejected(tmp_path, monkeypatch):
    fixture(tmp_path, monkeypatch)
    spec = load_spec()
    Path(spec['_prefix']['ranks'][0]['prefix_file']).write_bytes(b'broken')
    ledger = TrainingLedger(tmp_path / 'ledger', 0, 32)
    with pytest.raises(ValueError, match='prefix copy changed'):
        restore_prefix(ledger, spec)
    ledger.close()


def acceptance_fixture(tmp_path, monkeypatch):
    from accept_pilot_training import verify_resume_evidence
    path = fixture(tmp_path, monkeypatch)
    spec = json.loads(path.read_text())
    prefix = json.loads(Path(spec['prefix_report']).read_text())
    audit_path = Path(spec['checkpoint_report'])
    audited = json.loads(audit_path.read_text())
    for rank in range(16):
        audited['files'][f'global_step1/bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt'] = {'sha256': f'opt-{rank}'}
    audit_path.write_text(json.dumps(audited))
    spec['checkpoint_report_sha256'] = file_sha(audit_path)
    path.write_text(json.dumps(spec))
    spec_sha = file_sha(path)
    root, folder = tmp_path / 'run', tmp_path / 'run/consumption'
    folder.mkdir(parents=True)
    for rank, old in enumerate(prefix['ranks']):
        rows = {
            'segment': {'spec_sha256': spec_sha, 'checkpoint': spec['checkpoint'], 'prefix': old,
                        'valid_old_steps': [0, 1], 'new_steps': [1, 2]},
            'skip': {'status': 'encoded_prefix_skipped_once', 'rows': 16, 'prefix_sha256': old['prefix_sha256']},
            'restored': {'status': 'optimizer_master_weights_scheduler_restored', 'step': 1,
                         'global_samples': 256, 'world_size': 16, 'optimizer_file_sha256': f'opt-{rank}',
                         'online_model_tensors_exact': 724},
            'rng': {'status': 'rng_restored_before_resumed_update', 'step': 1, 'rank': rank,
                    'checkpoint': spec['checkpoint']},
            'consumption': {'resume_spec_sha256': spec_sha, 'inherited_rows': 16, 'new_rows': 16},
        }
        for name, value in rows.items():
            (folder / f'{name}.rank{rank}.json').write_text(json.dumps(value))
        (root / f'input_guard.rank{rank}.json').write_text(json.dumps({
            'resume_spec_sha256': spec_sha, 'resume_step': 1,
            'resume_checkpoint_files': sorted(audited['files'])[rank::16]}))
    ready = {'resume_spec': str(path), 'resume_spec_sha256': spec_sha,
             'world_size': 16, 'recipe_manifest_sha256': 'recipe'}
    saved = {'resume_from_checkpoint': spec['checkpoint'], 'resume_only_model': False,
             'ignore_data_skip': False, 'max_steps': 2}
    return verify_resume_evidence, root, folder, ready, saved


def test_final_acceptance_separates_inherited_and_new_samples(tmp_path, monkeypatch):
    verify, root, folder, ready, saved = acceptance_fixture(tmp_path, monkeypatch)
    result = verify(root, folder, ready, saved)
    assert result['inherited_rows'] == result['new_rows'] == 256
    assert result['total_rows'] == 512 and result['new_steps'] == 1


@pytest.mark.parametrize(('name', 'key', 'value'), [
    ('skip', 'rows', 32),
    ('restored', 'optimizer_file_sha256', 'other-checkpoint'),
    ('restored', 'online_model_tensors_exact', 723),
    ('rng', 'step', 0),
    ('consumption', 'new_rows', 32),
])
def test_final_acceptance_rejects_wrong_restore_or_sample_accounting(tmp_path, monkeypatch, name, key, value):
    verify, root, folder, ready, saved = acceptance_fixture(tmp_path, monkeypatch)
    path = folder / f'{name}.rank7.json'
    row = json.loads(path.read_text())
    row[key] = value
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='rank 7'):
        verify(root, folder, ready, saved)


def test_final_acceptance_rejects_duplicate_checkpoint_coverage(tmp_path, monkeypatch):
    verify, root, folder, ready, saved = acceptance_fixture(tmp_path, monkeypatch)
    path = root / 'input_guard.rank1.json'
    row = json.loads(path.read_text())
    row['resume_checkpoint_files'].append(json.loads((root / 'input_guard.rank0.json').read_text())['resume_checkpoint_files'][0])
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='exactly once'):
        verify(root, folder, ready, saved)
