"""Consumption evidence counts successful steps and rejects hidden repeats."""
import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pilot_sft import TrainingLedger  # noqa: E402
import pilot_sft  # noqa: E402
from verify_pilot_consumption import verify  # noqa: E402


@pytest.mark.parametrize('world', [8, 16, 32, 64])
def test_scaling_preserves_global_batch_and_exact_pass(world):
    rows, steps, accumulation = pilot_sft.distributed_budget({'training_rows': 7680}, world)
    assert rows * world == 7680
    assert steps == 30 and accumulation * world == 256
    assert 128 // world >= 2 and rows == steps * accumulation


@pytest.mark.parametrize('world,rows', [(1, 7680), (128, 7680), (8, 7681), (8, 0)])
def test_unsupported_topology_or_unaligned_data_is_rejected(world, rows):
    with pytest.raises(ValueError, match='GBS-aligned'):
        pilot_sft.distributed_budget({'training_rows': rows}, world)


def item(oid, repeat=False):
    return [{"occurrence_id": oid, "element": "markdown", "is_tail_repeat": repeat}]


def test_consumption_preserves_explicit_repeats_and_measured_token_counts(tmp_path):
    ledger = TrainingLedger(tmp_path, 0, 2)
    ledger.record(item("a"), 15)
    ledger.record(item("a-repeat", True), 17)
    result = ledger.finish(1, 1)
    assert result["rows"] == result["unique_occurrences"] == 2
    assert result["supervised_tokens"] == 32 and result["tail_repeats"] == 1
    with gzip.open(result["trace"], "rt") as stream:
        assert [json.loads(v)["id"] for v in stream] == ["a", "a-repeat"]


def test_consumption_rejects_duplicate_occurrence_and_early_completion(tmp_path):
    ledger = TrainingLedger(tmp_path, 0, 2)
    ledger.record(item("a"), 15)
    with pytest.raises(ValueError, match="repeated"):
        ledger.record(item("a"), 15)
    with pytest.raises(ValueError, match="incomplete"):
        ledger.finish(1, 1)


def test_consumption_never_appends_to_another_run(tmp_path):
    ledger = TrainingLedger(tmp_path, 0, 1)
    with pytest.raises(FileExistsError):
        TrainingLedger(tmp_path, 0, 1)
    ledger.close()


def test_metadata_survives_padding_free_batch_replacement(monkeypatch):
    metadata = {"record_id": "row-1", "source_record_id": "source-1",
                "occurrence_id": "a:1:0", "is_tail_repeat": False,
                "element": "markdown", "language": "zh"}
    batch = [{"input_ids": [1, 2], "labels": [-100, 2],
              "_extra_kwargs": metadata}]

    def mutating_collator(template, values, **kwargs):
        assert all("_extra_kwargs" not in value for value in values)
        values[:] = [{"input_ids": [1, 2], "labels": [-100, 2]}]
        return values[0]

    monkeypatch.setattr(pilot_sft, "_COLLATOR", mutating_collator)
    result = pilot_sft.data_collator(None, batch)
    assert result["_sdd_metadata"] == [{k: metadata[k] for k in pilot_sft.META_KEYS}]
    assert result["input_ids"] == [1, 2] and result["labels"] == [-100, 2]
    assert not set(pilot_sft.META_KEYS).intersection(result)
    assert "language" not in result
    assert batch[0]["_extra_kwargs"] == metadata


def test_missing_metadata_fails_before_model_collation(monkeypatch):
    def unexpected_collator(*args, **kwargs):
        pytest.fail("metadata must be validated before model collation")

    monkeypatch.setattr(pilot_sft, "_COLLATOR", unexpected_collator)
    with pytest.raises(ValueError, match="record_id"):
        pilot_sft.data_collator(None, [{"input_ids": [1]}])


def make_completed_trace(folder, rank, occurrence):
    ledger = TrainingLedger(folder, rank, 1)
    ledger.record(item(occurrence), 15 + rank)
    ledger.finish(1, 1)


def test_global_verifier_reconciles_population_and_measured_tokens(tmp_path):
    traces = tmp_path / "traces"
    make_completed_trace(traces, 0, "a")
    make_completed_trace(traces, 1, "b")
    result = verify([("a", "markdown", 0), ("b", "markdown", 0)], traces,
                    2, 1, 2, tmp_path / "check.sqlite")
    assert result["rows"] == result["unique_occurrences"] == 2
    assert result["supervised_tokens"] == 31
    assert result["task_counts"] == {"markdown": 2}


def test_global_verifier_rejects_cross_rank_repeat_despite_valid_rank_summaries(tmp_path):
    traces = tmp_path / "traces"
    make_completed_trace(traces, 0, "a")
    make_completed_trace(traces, 1, "a")
    with pytest.raises(ValueError, match="duplicate occurrence across"):
        verify([("a", "markdown", 0), ("b", "markdown", 0)], traces,
               2, 1, 2, tmp_path / "check.sqlite")


def test_global_verifier_rejects_equal_count_but_wrong_population(tmp_path):
    traces = tmp_path / "traces"
    make_completed_trace(traces, 0, "a")
    make_completed_trace(traces, 1, "wrong")
    with pytest.raises(ValueError, match="population differs"):
        verify([("a", "markdown", 0), ("b", "markdown", 0)], traces,
               2, 1, 2, tmp_path / "check.sqlite")
