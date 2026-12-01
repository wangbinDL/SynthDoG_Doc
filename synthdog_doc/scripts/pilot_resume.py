"""Same-world resume with immutable checkpoint and original-consumption evidence.

No checkpoint is rewritten. Old trace records are copied into a new ledger,
while the trainer restores its own optimizer, scheduler, and random state.
"""
import gc
import gzip
import hashlib
import json
import os
import random
import time
from pathlib import Path


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def pinned_json(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f'resume evidence changed: {path}')
    return json.loads(raw)


def load_spec():
    path = os.environ.get('SDD_RESUME_SPEC')
    if not path:
        return None
    value = pinned_json(path, os.environ['SDD_RESUME_SPEC_SHA256'])
    if value.get('status') != 'resume_ready' or value.get('schema') != 1:
        raise ValueError('resume specification is not ready')
    world, step, total = value['world_size'], value['step'], value['max_steps']
    if (type(world) is not int or world not in (8, 16, 32, 64) or
            type(step) is not int or type(total) is not int or not 0 < step < total):
        raise ValueError('invalid same-world resume budget')
    if world != int(os.environ['WORLD_SIZE']):
        raise ValueError('resume cannot change world size')
    state = json.loads((Path(value['checkpoint']) / 'trainer_state.json').read_text())
    if state['global_step'] != step or state['max_steps'] != total:
        raise ValueError('resume checkpoint does not match declared step')
    prefix = pinned_json(value['prefix_report'], value['prefix_report_sha256'])
    if (prefix['status'] != 'prefix_sequence_verified' or prefix['world_size'] != world or
            prefix['checkpoint_step'] != step or prefix['rows'] != step * 256 or
            prefix['recipe_manifest_sha256'] != value['recipe_manifest_sha256'] or
            len(prefix['ranks']) != world or
            {r['rank'] for r in prefix['ranks']} != set(range(world))):
        raise ValueError('resume prefix and checkpoint disagree')
    checkpoint = pinned_json(value['checkpoint_report'], value['checkpoint_report_sha256'])
    if (checkpoint['status'] != 'checkpoint_payloads_read_and_states_loadable' or
            checkpoint['checkpoint'] != value['checkpoint'] or
            checkpoint['world_size'] != world or checkpoint['step'] != step):
        raise ValueError('checkpoint audit is for another run')
    value['_prefix'] = prefix
    value['_files'] = checkpoint['files']
    value['_spec_sha256'] = os.environ['SDD_RESUME_SPEC_SHA256']
    return value


def rank_prefix(spec, rank):
    row = next(r for r in spec['_prefix']['ranks'] if r['rank'] == rank)
    if (row['rows'] != spec['step'] * (256 // spec['world_size']) or
            len(row['next_optimizer_ids']) != 256 // spec['world_size']):
        raise ValueError('resume rank prefix budget differs')
    if file_sha(row['prefix_file']) != row['prefix_file_sha256']:
        raise ValueError('original prefix copy changed')
    return row


def verify_checkpoint_partition(spec, rank):
    root = Path(spec['checkpoint']).resolve()
    expected = spec['_files']
    observed = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if observed != set(expected):
        raise ValueError('resume checkpoint file population changed')
    checked = []
    for name in sorted(expected)[rank::spec['world_size']]:
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError('checkpoint file escapes its directory')
        if path.stat().st_size != expected[name]['bytes'] or file_sha(path) != expected[name]['sha256']:
            raise ValueError(f'resume checkpoint changed: {name}')
        checked.append(name)
    return checked


def restore_prefix(ledger, spec):
    row = rank_prefix(spec, ledger.rank)
    digest = hashlib.sha256()
    with gzip.open(row['prefix_file'], 'rb') as stream:
        for line in stream:
            value = json.loads(line)
            if (type(value['supervised_tokens']) is not int or value['supervised_tokens'] <= 0 or
                    type(value['repeat']) is not bool):
                raise ValueError('invalid inherited consumption record')
            digest.update(line)
            ledger.record([{'occurrence_id': value['id'], 'element': value['task'],
                            'is_tail_repeat': value['repeat']}], value['supervised_tokens'])
    if ledger.rows != row['rows'] or digest.hexdigest() != row['prefix_sha256']:
        raise ValueError('inherited trace length or contents differ')
    ledger.resume_prefix = row
    ledger.resume_spec = spec
    receipt = {'status': 'original_prefix_copied', 'checkpoint': spec['checkpoint'],
               'spec_sha256': spec['_spec_sha256'], 'prefix': row,
               'valid_old_steps': [0, spec['step']], 'new_steps': [spec['step'], spec['max_steps']]}
    (ledger.folder / f'segment.rank{ledger.rank}.json').write_text(json.dumps(receipt, indent=2))


def resumed_batches(dispatcher, ledger):
    """Keep the installed per-rank dispatcher, verifying every skipped record."""
    import torch
    import torch.distributed as dist
    from swift.utils import to_device

    row = ledger.resume_prefix
    if dispatcher.skip_batches != row['rows'] or getattr(ledger, 'skip_started', False):
        raise ValueError('resume data skip is missing, repeated, or has the wrong length')
    ledger.skip_started = True
    started = time.monotonic()
    iterator = iter(dispatcher.base_dataloader)
    with gzip.open(row['prefix_file'], 'rt') as expected:
        for index in range(row['rows']):
            batch = next(iterator)
            value = json.loads(next(expected))
            meta = batch['_sdd_metadata']
            if (len(meta) != 1 or meta[0]['occurrence_id'] != value['id'] or
                    meta[0]['element'] != value['task'] or
                    bool(meta[0]['is_tail_repeat']) != value['repeat'] or
                    int((batch['labels'] != -100).sum()) != value['supervised_tokens']):
                raise ValueError(f'encoded skip differs at rank={ledger.rank}, row={index}')
            if (index + 1) % 512 == 0:
                print('SDD_RESUME_SKIP', ledger.rank, index + 1, row['rows'], flush=True)
    (ledger.folder / f'skip.rank{ledger.rank}.json').write_text(json.dumps({
        'status': 'encoded_prefix_skipped_once', 'rows': row['rows'],
        'elapsed_seconds': time.monotonic() - started,
        'prefix_sha256': row['prefix_sha256'],
    }, indent=2))
    del batch
    while True:
        try:
            batch, exhausted = next(iterator), False
        except StopIteration:
            batch, exhausted = None, True
        if dist.is_initialized():
            flag = torch.tensor([int(exhausted)], device='cuda' if torch.cuda.is_available() else 'cpu')
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
            exhausted = bool(flag.item())
        if exhausted:
            break
        if dispatcher.device:
            batch = to_device(batch, dispatcher.device)
        yield batch


def assert_tree_equal(actual, expected, label):
    import numpy as np
    import torch
    if isinstance(expected, torch.Tensor):
        if (not isinstance(actual, torch.Tensor) or actual.dtype != expected.dtype or
                actual.shape != expected.shape or not torch.equal(actual.detach().cpu(), expected.cpu())):
            raise ValueError(f'restored tensor differs: {label}')
    elif isinstance(expected, np.ndarray):
        if (not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype or
                actual.shape != expected.shape or not np.array_equal(actual, expected)):
            raise ValueError(f'restored random state differs: {label}')
    elif isinstance(expected, dict):
        if set(actual) != set(expected):
            raise ValueError(f'restored state keys differ: {label}')
        for key in expected:
            assert_tree_equal(actual[key], expected[key], f'{label}/{key}')
    elif isinstance(expected, list | tuple):
        if len(actual) != len(expected):
            raise ValueError(f'restored sequence differs: {label}')
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            assert_tree_equal(a, b, f'{label}/{i}')
    elif actual != expected:
        raise ValueError(f'restored value differs: {label}')


def verify_restored_state(trainer, ledger):
    import torch
    from safetensors import safe_open
    spec = ledger.resume_spec
    engine = trainer.model_wrapped
    if (trainer.state.global_step != spec['step'] or engine.global_steps != spec['step'] or
            engine.global_samples != spec['step'] * 256 or engine.dp_world_size != spec['world_size'] or
            trainer.args.ignore_data_skip or trainer.args.resume_only_model):
        raise ValueError('trainer did not restore the full same-world checkpoint')
    root = Path(spec['checkpoint'])
    # ZeRO's FP32 master weights do not prove the live BF16 module was loaded.
    # Compare every live tensor on every rank before the first resumed update.
    mapping = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
    online = engine.module.state_dict()
    if len(mapping) != 724 or set(online) != set(mapping):
        raise ValueError('restored online model tensor population differs')
    checked_tensors = 0
    for shard in sorted(set(mapping.values())):
        with safe_open(root / shard, framework='pt', device='cpu') as saved_model:
            wanted = {name for name, filename in mapping.items() if filename == shard}
            if set(saved_model.keys()) != wanted:
                raise ValueError('restored model index and shard differ')
            for name in sorted(wanted):
                saved_tensor = saved_model.get_tensor(name)
                if not torch.isfinite(saved_tensor).all():
                    raise ValueError('nonfinite saved model tensor: ' + name)
                assert_tree_equal(online[name], saved_tensor, 'online_model/' + name)
                checked_tensors += 1
                del saved_tensor
    del online
    opt_path = root / f'global_step{spec["step"]}' / f'bf16_zero_pp_rank_{ledger.rank}_mp_rank_00_optim_states.pt'
    saved = torch.load(opt_path, map_location='cpu', weights_only=False)['optimizer_state_dict']
    assert_tree_equal(engine.optimizer.optimizer.state_dict(), saved['base_optimizer_state'], 'optimizer')
    assert_tree_equal(engine.optimizer.single_partition_of_fp32_groups,
                      saved['single_partition_of_fp32_groups'], 'fp32_master_weights')
    del saved
    schedule = torch.load(root / 'scheduler.pt', map_location='cpu', weights_only=False)
    assert_tree_equal(trainer.lr_scheduler.state_dict(), schedule, 'scheduler')
    # Loading ZeRO states can leave large unused CUDA allocator blocks. NCCL
    # allocates outside that pool on its first norm reduction; give those blocks
    # back before activations grow. No live model/optimizer state is changed.
    memory_before = {'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved()}
    gc.collect()
    torch.cuda.empty_cache()
    memory_after = {'allocated': torch.cuda.memory_allocated(), 'reserved': torch.cuda.memory_reserved()}
    receipt = {'status': 'optimizer_master_weights_scheduler_restored', 'step': spec['step'],
               'global_samples': engine.global_samples, 'world_size': engine.dp_world_size,
               'online_model_tensors_exact': checked_tensors,
               'optimizer_file_sha256': spec['_files'][str(opt_path.relative_to(root))]['sha256'],
               'learning_rates': trainer.lr_scheduler.get_last_lr(),
               'cuda_memory_before_release': memory_before, 'cuda_memory_after_release': memory_after}
    (ledger.folder / f'restored.rank{ledger.rank}.json').write_text(json.dumps(receipt, indent=2))
    print('SDD_RESTORE_STATE_VERIFIED', ledger.rank, spec['step'], flush=True)


def verify_restored_rng(trainer, ledger, checkpoint):
    import numpy as np
    import torch
    if Path(checkpoint).resolve() != Path(ledger.resume_spec['checkpoint']).resolve():
        raise ValueError('random state loaded from another checkpoint')
    expected = torch.load(Path(checkpoint) / f'rng_state_{ledger.rank}.pth',
                          map_location='cpu', weights_only=False)
    actual = {'python': random.getstate(), 'numpy': np.random.get_state(), 'cpu': torch.random.get_rng_state()}
    if 'cuda' in expected:
        actual['cuda'] = torch.cuda.random.get_rng_state_all()
    assert_tree_equal(actual, expected, 'rng')
    (ledger.folder / f'rng.rank{ledger.rank}.json').write_text(json.dumps({
        'status': 'rng_restored_before_resumed_update', 'step': trainer.state.global_step,
        'rank': ledger.rank, 'checkpoint': str(checkpoint),
    }, indent=2))


def tensor_fingerprints(inputs):
    """Small bounded diagnostic: all nested tensors in selected microbatches."""
    import torch
    result = {}
    def visit(key, value):
        if isinstance(value, torch.Tensor):
            raw = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
            result[key] = {'shape': list(value.shape), 'dtype': str(value.dtype),
                           'sha256': hashlib.sha256(raw).hexdigest()}
        elif isinstance(value, dict):
            for name, child in value.items():
                visit(f'{key}/{name}', child)
        elif isinstance(value, list | tuple):
            for index, child in enumerate(value):
                visit(f'{key}/{index}', child)
    for key, value in inputs.items():
        visit(key, value)
    return result
