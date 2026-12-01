"""Run the existing Swift streaming entry with auditable sample consumption.

The experiment config enables this entry explicitly. No shared trainer or model
code is edited. Dataset metadata is removed before model forward and written
only after a successful training_step, so prefetched examples are not counted.
"""
import atexit
import collections
import gzip
import hashlib
import json
import math
import os
from pathlib import Path

META_KEYS = ("record_id", "source_record_id", "is_tail_repeat", "occurrence_id", "element")
_COLLATOR = None
_STEP = None
_INIT = None
_ITER = None
_LEDGER = None
_EXPECTED_ROWS = None
_RESUME = None
_RNG_LOAD = None
_DIAGNOSTIC_LIMIT = int(os.environ.get('SDD_DIAGNOSTIC_MICROBATCHES', '0'))


def distributed_budget(recipe, world):
    """Scale rank count while preserving one pass and global batch 256."""
    rows = recipe['training_rows']
    if world not in (8, 16, 32, 64) or rows <= 0 or rows % 256:
        raise ValueError('pilot requires 8/16/32/64 ranks and GBS-aligned frozen rows')
    # 128 equal shards, two workers per rank: every worker has at least a shard.
    return rows // world, rows // 256, 256 // world


class TrainingLedger:
    def __init__(self, folder, rank, expected_rows):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.rank = rank
        self.expected_rows = expected_rows
        self.rows = 0
        self.supervised_tokens = 0
        self.tasks = collections.Counter()
        self.repeats = 0
        self.seen = set()
        self.path = self.folder / f"consumed.rank{rank}.jsonl.gz"
        # A fresh experiment cannot silently append to evidence from another run.
        self.stream = gzip.open(self.path, "xt", encoding="utf-8")  # noqa: SIM115 - ledger owns this stream
        atexit.register(self.close)

    def record(self, metadata, supervised_tokens):
        if len(metadata) != 1 or supervised_tokens <= 0:
            raise ValueError("pilot requires microbatch=1 and nonempty supervision")
        value = metadata[0]
        oid = value["occurrence_id"]
        if not oid or oid in self.seen:
            raise ValueError(f"missing or repeated training occurrence: {oid}")
        if self.rows >= self.expected_rows:
            raise ValueError("consumed more examples than the frozen per-rank budget")
        self.seen.add(oid)
        self.rows += 1
        self.tasks[value["element"]] += 1
        self.repeats += int(value["is_tail_repeat"])
        self.supervised_tokens += int(supervised_tokens)
        self.stream.write(json.dumps({"id": oid, "task": value["element"],
                                      "repeat": bool(value["is_tail_repeat"]),
                                      "supervised_tokens": int(supervised_tokens)}) + "\n")
        if self.rows % 256 == 0:
            self.stream.flush()

    def close(self):
        if not self.stream.closed:
            self.stream.close()

    def finish(self, global_step, expected_steps):
        self.close()
        if self.rows != self.expected_rows or global_step != expected_steps:
            raise ValueError(f"incomplete training: rows={self.rows}/{self.expected_rows}, "
                             f"steps={global_step}/{expected_steps}")
        h = hashlib.sha256()
        with self.path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        result = {"rank": self.rank, "rows": self.rows, "unique_occurrences": len(self.seen),
                  "supervised_tokens": self.supervised_tokens, "task_counts": dict(self.tasks),
                  "tail_repeats": self.repeats, "global_step": global_step,
                  "trace": str(self.path), "sha256": h.hexdigest(), "status": "consumption_complete"}
        if hasattr(self, 'resume_prefix'):
            result['inherited_rows'] = self.resume_prefix['rows']
            result['new_rows'] = self.rows - self.resume_prefix['rows']
            result['resume_spec_sha256'] = self.resume_spec['_spec_sha256']
        p = self.folder / f"consumption.rank{self.rank}.json"
        p.with_suffix(".tmp").write_text(json.dumps(result, indent=2))
        p.with_suffix(".tmp").replace(p)
        return result


def data_collator(self, batch, **kwargs):
    if len(batch) != 1:
        raise ValueError("pilot consumption contract requires microbatch=1")
    metadata = []
    model_batch = []
    for value in batch:
        extra = value.get("_extra_kwargs") or {}
        for key in META_KEYS:
            if key not in extra:
                raise ValueError(f"training metadata lost before collation: {key}")
        metadata.append({key: extra[key] for key in META_KEYS})
        # Swift's padding-free collator replaces batch[:] with a packed row,
        # which discards _extra_kwargs before its public collator reads them.
        # Capture provenance first and keep it out of model.forward in all modes.
        model_batch.append({key: item for key, item in value.items()
                            if key != "_extra_kwargs"})
    result = _COLLATOR(self, model_batch, **kwargs)
    result["_sdd_metadata"] = metadata
    return result


def training_step(self, model, inputs, *args, **kwargs):
    metadata = inputs.pop("_sdd_metadata")
    labels = inputs.get("labels")
    if labels is None:
        raise ValueError("no labels in training microbatch")
    supervised = int((labels != -100).sum().item())
    if _RESUME:
        offset = _LEDGER.rows - _LEDGER.resume_prefix['rows']
        expected = _LEDGER.resume_prefix['next_optimizer_ids']
        if offset < len(expected) and metadata[0]['occurrence_id'] != expected[offset]:
            raise ValueError('first resumed optimizer batch differs from the verified sequence')
    evidence = None
    if _LEDGER.rows < _DIAGNOSTIC_LIMIT:
        from pilot_resume import tensor_fingerprints
        evidence = {'row': _LEDGER.rows + 1, 'step_before_update': self.state.global_step,
                    'id': metadata[0]['occurrence_id'], 'inputs': tensor_fingerprints(inputs)}
    loss = _STEP(self, model, inputs, *args, **kwargs)
    if not math.isfinite(float(loss.item())):
        failure = {'status': 'nonfinite_training_microbatch', 'rank': _LEDGER.rank,
                   'row': _LEDGER.rows + 1, 'step_before_update': self.state.global_step,
                   'metadata': metadata, 'loss': str(float(loss.item())), 'input_evidence': evidence}
        (_LEDGER.folder / f'failure.rank{_LEDGER.rank}.json').write_text(json.dumps(failure, indent=2))
        raise ValueError("nonfinite pilot training loss")
    _LEDGER.record(metadata, supervised)
    if evidence is not None:
        evidence['loss'] = float(loss.item())
        with (_LEDGER.folder / f'inputs.rank{_LEDGER.rank}.jsonl').open('a') as stream:
            stream.write(json.dumps(evidence) + '\n')
    return loss


def dispatcher_iter(self):
    if self.skip_batches and not _RESUME:
        raise ValueError("resume requires a separately reconciled consumption trace")
    if _RESUME:
        from pilot_resume import resumed_batches
        iterator = resumed_batches(self, _LEDGER)
        expected_rows = _EXPECTED_ROWS - _LEDGER.resume_prefix['rows']
    else:
        iterator = _ITER(self)
        expected_rows = _EXPECTED_ROWS
    delivered = 0
    for value in iterator:
        delivered += 1
        if delivered > expected_rows:
            raise ValueError("stream contains more than the frozen per-rank budget")
        yield value
    if delivered != expected_rows:
        raise ValueError(f"early distributed EOF: {delivered}/{expected_rows}")


def install():
    global _COLLATOR, _STEP, _INIT, _ITER, _EXPECTED_ROWS, _RESUME, _RNG_LOAD
    # Importing the repository entry installs its tested rank/worker sharding.
    import sab_sft  # noqa: F401
    import swift.dataloader.dispatcher as dispatcher
    from swift.template.base import Template
    from swift.trainers import Seq2SeqTrainer
    from transformers import TrainerCallback

    manifest = json.loads(Path(os.environ["SDD_RECIPE_MANIFEST"]).read_text())
    recipe = manifest["arms"][os.environ["SDD_RECIPE_ARM"]]
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if manifest["status"] != "frozen":
        raise ValueError("recipe is not frozen")
    _EXPECTED_ROWS, expected_steps, accumulation = distributed_budget(recipe, world)
    if os.environ.get('SDD_RESUME_SPEC'):
        from pilot_resume import file_sha, load_spec
        _RESUME = load_spec()
        if (_RESUME['max_steps'] != expected_steps or
                _RESUME['recipe_manifest_sha256'] != file_sha(os.environ['SDD_RECIPE_MANIFEST'])):
            raise ValueError('resume plan does not match the active dataset')

    class Completion(TrainerCallback):
        def __init__(self, trainer):
            self.trainer = trainer

        def on_train_begin(self, args, state, control, **kwargs):
            if _RESUME:
                from pilot_resume import verify_restored_state
                verify_restored_state(self.trainer, _LEDGER)

        def on_train_end(self, args, state, control, **kwargs):
            result = _LEDGER.finish(state.global_step, expected_steps)
            print("SDD_CONSUMPTION_COMPLETE", json.dumps(result), flush=True)

    def init(self, *args, **kwargs):
        global _LEDGER
        _INIT(self, *args, **kwargs)
        if self.args.max_steps != expected_steps or self.args.gradient_accumulation_steps != accumulation:
            raise ValueError("optimizer budget disagrees with frozen recipe")
        if self.args.per_device_train_batch_size != 1 or self.template.remove_unused_columns:
            raise ValueError("set microbatch=1 and remove_unused_columns=false")
        if self.args.dataloader_num_workers != 2 or hasattr(self.train_dataset, "__len__"):
            raise ValueError("pilot requires two workers and a streaming dataset")
        folder = Path(self.args.output_dir) / "consumption"
        _LEDGER = TrainingLedger(folder, int(os.environ.get("RANK", "0")), _EXPECTED_ROWS)
        if _RESUME:
            from pilot_resume import restore_prefix
            if (self.args.resume_from_checkpoint != _RESUME['checkpoint'] or
                    self.args.ignore_data_skip or self.args.resume_only_model):
                raise ValueError('full-state trainer resume is required')
            restore_prefix(_LEDGER, _RESUME)
        self.add_callback(Completion(self))

    def rng_load(self, checkpoint):
        result = _RNG_LOAD(self, checkpoint)
        if _RESUME:
            from pilot_resume import verify_restored_rng
            verify_restored_rng(self, _LEDGER, checkpoint)
        return result

    _COLLATOR = Template.data_collator
    Template.data_collator = data_collator
    _STEP = Seq2SeqTrainer.training_step
    Seq2SeqTrainer.training_step = training_step
    _INIT = Seq2SeqTrainer.__init__
    Seq2SeqTrainer.__init__ = init
    _ITER = dispatcher.DataLoaderDispatcher.__iter__
    dispatcher.DataLoaderDispatcher.__iter__ = dispatcher_iter
    _RNG_LOAD = Seq2SeqTrainer._load_rng_state
    Seq2SeqTrainer._load_rng_state = rng_load


if os.environ.get("SDD_RECIPE_MANIFEST"):
    install()

if __name__ == "__main__":
    from swift.cli.sft import try_init_unsloth
    from swift.cli.utils import try_use_single_device_mode
    from swift.pipelines import sft_main
    from swift.ray_utils import try_init_ray

    try_use_single_device_mode()
    try_init_unsloth()
    try_init_ray()
    sft_main()
