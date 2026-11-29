"""Check isolation, distributed coverage and image/target identity on toy data."""
import collections
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from audit_pilot_training import AUDIT_SCHEMA  # noqa: E402
from freeze_pilot_recipes import (  # noqa: E402
    ARMS, BUCKETS, GLOBAL_BATCH, PROMPTS, SHARDS_PER_BUCKET, RemainingWeights,
    balanced_plan, build_metadata, finish_bucket, source_fragments,
)
from prepare_pilot_synthetic import file_sha, schema  # noqa: E402
from verify_pilot_recipe_files import (  # noqa: E402
    check_recipe_budget, load_prompt_contract, verify_bucket,
)
import freeze_pilot_recipes as recipe_builder  # noqa: E402


@pytest.mark.parametrize("size", [1, 7, 255, 256, 257, 205142])
def test_balanced_plan_has_complete_unique_pass_and_explicit_bounded_repeats(size):
    ids = list(range(size))
    plan = balanced_plan(ids)
    assert plan == balanced_plan(ids)
    assert len(plan) % GLOBAL_BATCH == 0
    assert 0 <= len(plan) - size < GLOBAL_BATCH
    assert collections.Counter(rid for rid, _, rep in plan if rep == 0) == collections.Counter(ids)
    counts = collections.Counter(bucket for _, bucket, _ in plan)
    assert len(counts) == BUCKETS and len(set(counts.values())) == 1
    assert all(n % SHARDS_PER_BUCKET == 0 for n in counts.values())
    assert {rep for _, _, rep in plan if rep} == set(range(1, len(plan) - size + 1))


def test_remaining_weights_includes_zero_buckets_and_last_record():
    weights = RemainingWeights([0, 2, 0, 1])
    assert [weights.pick(i) for i in range(3)] == [1, 1, 3]
    weights.add(1, -2)
    assert weights.total == 1 and weights.pick(0) == 3
    weights.add(3, -1)
    with pytest.raises(ValueError):
        weights.pick(0)


def sample(rid, task, image, target, parent=None, document=None, status="ok"):
    return dict(record_id=rid, element=task, image=image.encode(), target=target,
                parent_page=parent or rid, document_id=document, status=status)


@pytest.fixture
def frozen_plan(tmp_path):
    families = {
        "real": [
            sample("good", "text", "real-1", "hello", document="book-good"),
            sample("duplicate", "text", "real-1", "hello", document="book-other"),
            sample("leak", "text", "real-2", "leak", document="book-bad", status="eval_text_overlap"),
            sample("sibling", "text", "real-3", "sibling", document="book-bad"),
            sample("conflict-a", "text", "real-4", "first"),
            sample("conflict-b", "text", "real-4", "second"),
            sample("formula", "formula", "real-1", "x+y"),
            sample("bad-identity", "text", "real-5", "five"),
            sample("bad-identity", "text", "real-6", "six"),
            sample("same-synth-input", "markdown", "page-1", "different target"),
        ],
        "synthetic": [sample("p1", "markdown", "page-1", "page one"),
                      sample("p2", "markdown", "page-2", "page two"),
                      sample("p3", "markdown", "page-3", "page three")],
        "elements": [sample("p1:layout", "layout", "page-1", "layout one", parent="p1"),
                     sample("p1:block", "text", "crop-1", "text one", parent="p1"),
                     sample("p2:layout", "layout", "page-2", "bad", parent="p2", status="invalid_layout_bbox"),
                     sample("p3:layout", "layout", "page-3", "layout three", parent="p3"),
                     sample("p3:block", "text", "crop-3", "leak", parent="p3", status="eval_text_overlap")],
    }
    for family, examples in families.items():
        folder = tmp_path / ("audit_" + family)
        folder.mkdir()
        source = tmp_path / (family + ".parquet")
        training, audit = [], []
        for index, value in enumerate(examples):
            training.append({"record_id": value["record_id"], "element": value["element"],
                             "images": [{"bytes": value["image"], "path": None}],
                             "messages": [{"role": "user", "content": PROMPTS[value["element"]]},
                                          {"role": "assistant", "content": value["target"]}]})
            audit.append({"source": str(source), "row": index,
                          **{k: value[k] for k in ("record_id", "element", "parent_page", "document_id", "status")},
                          "image_sha256": hashlib.sha256(value["image"]).hexdigest(),
                          "target_sha256": hashlib.sha256(value["target"].encode()).hexdigest(),
                          "width": 100, "height": 100, "length_upper": 280,
                          "visual_tokens_upper": 256, "target_tokens": 3})
        pq.write_table(pa.Table.from_pylist(training, schema=schema()), source)
        dest = folder / "part-0000.parquet"
        pq.write_table(pa.Table.from_pylist(audit, schema=AUDIT_SCHEMA), dest)
        (folder / "MANIFEST.json").write_text(json.dumps({
            "status": "audit_complete", "completed_parts": 1, "total_parts": 1, "rows": len(examples),
            "parts": [{"part": 0, "sha256": file_sha(dest)}]}))
    database = tmp_path / "PLAN.sqlite"
    report = build_metadata(tmp_path, database)
    return tmp_path, database, report


def test_common_pages_and_whole_document_exclusion_are_shared(frozen_plan):
    _, database, report = frozen_plan
    assert report["common_synthetic_pages"] == 1
    assert report["blocked_real_documents"] == 1
    assert report["blocked_synthetic_pages"] == 1
    assert report["image_conflict_groups"] == 1
    assert report["identity_conflict_groups"] == 1
    assert report["real_rows_excluded_to_preserve_common_synthetic_inputs"] == 1
    assert [report["arms"][arm]["unique_rows"] for arm in ARMS] == [3, 1, 3]
    with sqlite3.connect(database) as db:
        selected = set(db.execute("SELECT s.arm,r.record_id,r.element FROM selected s JOIN records r ON r.id=s.rid"))
    assert (0, "good", "text") in selected and (0, "formula", "formula") in selected
    assert {(arm, "p1", "markdown") for arm in range(3)} <= selected
    assert not any("p2" in rid or "p3" in rid or rid in {"leak", "sibling", "duplicate", "same-synth-input"}
                   for _, rid, _ in selected)


def test_materialization_readback_preserves_labels_and_exact_plan(frozen_plan):
    root, database, report = frozen_plan
    output = root / "delivery"
    with sqlite3.connect(database) as db:
        sources = [v[0] for v in db.execute("SELECT id FROM sources ORDER BY id")]
        expected = collections.Counter(db.execute(
            "SELECT p.arm,r.record_id,r.element,p.repeat FROM plan p JOIN records r ON r.id=p.rid"))
    fragments = [f for sid in sources for f in source_fragments((str(database), sid, str(output)))]
    actual = collections.Counter()
    occurrences = set()
    for arm, name in enumerate(ARMS):
        parts = []
        for bucket in range(BUCKETS):
            selected = [f for f in fragments if f["arm"] == arm and f["bucket"] == bucket]
            result = finish_bucket((arm, bucket, selected, str(output)))
            parts.extend(result["files"])
        assert len(parts) == 128 and {v["rows"] for v in parts} == {2}
        for part in parts:
            for row in pq.read_table(output / part["path"]).to_pylist():
                assert row["occurrence_id"] not in occurrences
                occurrences.add(row["occurrence_id"])
                repeat = int(row["record_id"].rsplit("-", 1)[1]) if row["is_tail_repeat"] else 0
                actual[(arm, row["source_record_id"], row["element"], repeat)] += 1
                if row["source_record_id"] == "good":
                    assert row["images"][0]["bytes"] == b"real-1"
                    assert row["messages"][1]["content"] == "hello"
        assert sum(v["rows"] for v in parts) == report["arms"][name]["training_rows"]
    assert actual == expected


def test_source_change_after_audit_fails_closed(frozen_plan):
    root, database, _ = frozen_plan
    source = root / "real.parquet"
    rows = pq.read_table(source).to_pylist()
    rows[0]["messages"][1]["content"] = "changed after audit"
    pq.write_table(pa.Table.from_pylist(rows, schema=schema()), source)
    with sqlite3.connect(database) as db:
        sid = db.execute("SELECT id FROM sources WHERE path=?", (str(source),)).fetchone()[0]
    with pytest.raises(AssertionError, match="target changed"):
        source_fragments((str(database), sid, str(root / "bad-delivery")))


@pytest.fixture
def final_bucket(frozen_plan):
    root, database, _ = frozen_plan
    output = root / "final-verification"
    with sqlite3.connect(database) as db:
        sources = [v[0] for v in db.execute("SELECT id FROM sources ORDER BY id")]
    fragments = [f for sid in sources for f in source_fragments((str(database), sid, str(output)))]
    result = finish_bucket((0, 0, [f for f in fragments if f["arm"] == 0 and f["bucket"] == 0],
                            str(output)))
    # Two-row toy shards test identity independently of the full-size mixing gate.
    return output, database, 0, 0, result["files"], 8, False


def test_final_recipe_verifier_matches_exact_plan_and_sampled_payloads(final_bucket):
    result = verify_bucket(final_bucket)
    assert result["rows"] == 32
    assert len(result["files"]) == 16
    assert result["sampled_image_rows"] == 32
    assert sum(result["unique_task_counts"].values()) + result["tail_repeats"] == 32


@pytest.mark.parametrize("corruption,reason", [
    ("duplicate", "duplicate or unexpected occurrence"),
    ("target", "prompt or target differs"),
    ("image", "sampled image payload differs"),
    ("task", "occurrence metadata differs"),
])
def test_final_verifier_rejects_equal_count_semantic_corruption(final_bucket, corruption, reason):
    root, _, _, _, files, _, _ = final_bucket
    part = files[0]
    path = root / part["path"]
    original = pq.read_table(path)
    rows = original.to_pylist()
    if corruption == "duplicate":
        rows[1] = rows[0]
    elif corruption == "target":
        rows[0]["messages"][1]["content"] += " changed"
    elif corruption == "image":
        rows[0]["images"][0]["bytes"] += b"changed"
    else:
        rows[0]["element"] = "table"
    pq.write_table(pa.Table.from_pylist(rows, schema=original.schema), path)
    # Even if a new file hash were recorded, PLAN must reject changed semantics.
    part["sha256"], part["bytes"] = file_sha(path), path.stat().st_size
    with pytest.raises(ValueError, match=reason):
        verify_bucket(final_bucket)


def test_final_verifier_rejects_missing_file_population(final_bucket):
    root, database, arm, bucket, files, samples, mixed = final_bucket
    with pytest.raises(ValueError, match="missing planned occurrences"):
        verify_bucket((root, database, arm, bucket, files[1:], samples, mixed))


def test_final_verifier_checks_shard_mixing_separately_from_bucket_coverage(final_bucket):
    with pytest.raises(ValueError, match="does not mix available source shards"):
        verify_bucket((*final_bucket[:-1], True))


@pytest.mark.parametrize("change", [
    {"training_rows": 511}, {"tail_repeats": 256, "unique_rows": 256},
    {"optimizer_steps": 3}, {"unique_rows": 499},
])
def test_final_budget_gate_rejects_wrong_training_contract(change):
    recipe = {"unique_rows": 500, "training_rows": 512, "tail_repeats": 12, "optimizer_steps": 2}
    check_recipe_budget(recipe)
    with pytest.raises(ValueError, match="one pass"):
        check_recipe_budget({**recipe, **change})


def test_prompt_contract_binds_verifier_to_audited_prompt_bytes(tmp_path):
    rows = [{"element": task, "prompt": prompt, "sha256": hashlib.sha256(prompt.encode()).hexdigest()}
            for task, prompt in PROMPTS.items()]
    path = tmp_path / "task-prompts.json"
    path.write_text(json.dumps({"prompts": rows}))
    assert set(load_prompt_contract(path, file_sha(path))) == set(PROMPTS)
    rows[0]["prompt"] += "changed"
    rows[0]["sha256"] = hashlib.sha256(rows[0]["prompt"].encode()).hexdigest()
    path.write_text(json.dumps({"prompts": rows}))
    with pytest.raises(ValueError, match="producer prompts differ"):
        load_prompt_contract(path, file_sha(path))


def test_producer_entry_refuses_to_reenter_a_published_recipe(tmp_path, monkeypatch):
    output = tmp_path / 'published'
    output.mkdir()
    manifest = output / 'MANIFEST.json'
    original = '{"status":"frozen"}'
    manifest.write_text(original)
    monkeypatch.setattr(recipe_builder.os.path, 'ismount', lambda _: True)
    monkeypatch.setattr(sys, 'argv', ['freeze_pilot_recipes', '--root', str(tmp_path / 'inputs'),
                                     '--out', str(output), '--run-dir', str(tmp_path / 'run')])
    with pytest.raises(ValueError, match='published recipe directory is immutable'):
        recipe_builder.main()
    assert manifest.read_text() == original
