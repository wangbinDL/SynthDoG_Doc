"""Freeze audited OCR recipes into equal-sized, mixed, resumable Parquet shards.

Run on a CPU worker with a real JFS mount. SQLite metadata lives in tmpfs while
building; images and durable outputs stay on JFS. A manifest distinguishes unique
training examples from the explicit, bounded repeats used to align DDP tails.
"""
import argparse
import collections
import hashlib
import json
import multiprocessing
import os
import random
import shutil
import sqlite3
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from prepare_pilot_elements import PROMPTS as ELEMENT_PROMPTS
from prepare_pilot_synthetic import MD_PROMPT, file_sha, schema

ARMS = ("A_real_synth", "B_synth", "C_synth_elements")
BUCKETS = 8
SHARDS_PER_BUCKET = 16
GLOBAL_BATCH = 256
SEED = 42
PROMPTS = {**ELEMENT_PROMPTS, "markdown": MD_PROMPT}
TRAIN_SCHEMA = schema().append(pa.field("source_record_id", pa.string())).append(
    pa.field("is_tail_repeat", pa.bool_())
).append(pa.field("occurrence_id", pa.string()))


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def balanced_plan(ids, seed=SEED):
    """Return (record id, bucket, repeat number), with equal DDP bucket sizes."""
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("recipe must contain unique, nonempty metadata row IDs")
    rng = random.Random(seed)
    rng.shuffle(ids)
    repeat_count = (-len(ids)) % GLOBAL_BATCH
    entries = [(rid, 0) for rid in ids]
    entries.extend((ids[i % len(ids)], i + 1) for i in range(repeat_count))
    rng.shuffle(entries)
    return [(rid, index % BUCKETS, repeat) for index, (rid, repeat) in enumerate(entries)]


class RemainingWeights:
    """Fenwick tree for a uniform draw over all remaining fragment records."""

    def __init__(self, counts):
        self.tree = [0] * (len(counts) + 1)
        self.total = 0
        for i, value in enumerate(counts):
            self.add(i, value)

    def add(self, index, delta):
        self.total += delta
        index += 1
        while index < len(self.tree):
            self.tree[index] += delta
            index += index & -index

    def pick(self, value):
        if not 0 <= value < self.total:
            raise ValueError("draw outside remaining population")
        index = 0
        bit = 1 << (len(self.tree).bit_length() - 1)
        while bit:
            candidate = index + bit
            if candidate < len(self.tree) and self.tree[candidate] <= value:
                value -= self.tree[candidate]
                index = candidate
            bit >>= 1
        return index


def build_metadata(root, database):
    db = sqlite3.connect(database)
    db.executescript("""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=MEMORY;
        CREATE TABLE sources(id INTEGER PRIMARY KEY, path TEXT UNIQUE);
        CREATE TABLE records(
            id INTEGER PRIMARY KEY, source_id INTEGER, row INTEGER, family TEXT,
            record_id TEXT, element TEXT, parent_page TEXT, document_id TEXT,
            image_sha TEXT, target_sha TEXT, status TEXT,
            target_tokens INTEGER, visual_tokens INTEGER, length_upper INTEGER
        );
    """)
    source_ids = {}
    source_manifests = {}
    for family in ("real", "synthetic", "elements"):
        folder = root / ("audit_" + family)
        manifest = json.loads((folder / "MANIFEST.json").read_text())
        assert manifest["status"] == "audit_complete"
        assert manifest["completed_parts"] == manifest["total_parts"]
        source_manifests[family] = file_sha(folder / "MANIFEST.json")
        count = 0
        for part in sorted(manifest["parts"], key=lambda v: v["part"]):
            audit = folder / f'part-{part["part"]:04d}.parquet'
            assert file_sha(audit) == part["sha256"], audit
            for batch in pq.ParquetFile(audit).iter_batches(batch_size=4096):
                values = []
                for row in batch.to_pylist():
                    path = row["source"]
                    if path not in source_ids:
                        sid = len(source_ids)
                        source_ids[path] = sid
                        db.execute("INSERT INTO sources VALUES (?,?)", (sid, path))
                    values.append((source_ids[path], row["row"], family, row["record_id"],
                                   row["element"], row["parent_page"], row["document_id"],
                                   row["image_sha256"], row["target_sha256"], row["status"],
                                   row["target_tokens"], row["visual_tokens_upper"], row["length_upper"]))
                db.executemany("INSERT INTO records VALUES (NULL,?,?,?,?,?,?,?,?,?,?,?,?,?)", values)
                count += len(values)
            db.commit()
        assert count == manifest["rows"], (family, count, manifest["rows"])
        print("METADATA_LOADED", family, count, flush=True)
    db.executescript("""
        CREATE INDEX record_source ON records(source_id,row);
        CREATE INDEX record_image ON records(family,element,image_sha,target_sha);
        CREATE INDEX record_identity ON records(family,element,record_id);
        CREATE INDEX record_parent ON records(family,element,parent_page);
        CREATE TABLE blocked_docs AS SELECT DISTINCT document_id FROM records
          WHERE family='real' AND status LIKE 'eval_%' AND document_id IS NOT NULL;
        CREATE UNIQUE INDEX blocked_doc_id ON blocked_docs(document_id);
        CREATE TABLE blocked_pages AS SELECT DISTINCT parent_page FROM records
          WHERE family IN ('synthetic','elements') AND status LIKE 'eval_%';
        CREATE UNIQUE INDEX blocked_page_id ON blocked_pages(parent_page);
        CREATE TABLE image_conflicts AS SELECT family,element,image_sha FROM records
          WHERE status='ok' GROUP BY family,element,image_sha
          HAVING COUNT(DISTINCT target_sha)>1;
        CREATE UNIQUE INDEX conflict_image ON image_conflicts(family,element,image_sha);
        CREATE TABLE identity_conflicts AS SELECT family,element,record_id FROM records
          WHERE status='ok' GROUP BY family,element,record_id
          HAVING COUNT(DISTINCT image_sha || target_sha)>1;
        CREATE UNIQUE INDEX conflict_id ON identity_conflicts(family,element,record_id);
        CREATE TABLE candidates AS
          SELECT id FROM (
            SELECT r.id,ROW_NUMBER() OVER(
                PARTITION BY r.family,r.element,r.image_sha,r.target_sha ORDER BY r.id
            ) AS duplicate_rank
            FROM records r WHERE r.status='ok'
            AND NOT EXISTS(SELECT 1 FROM blocked_docs b
                WHERE r.family='real' AND b.document_id=r.document_id)
            AND NOT EXISTS(SELECT 1 FROM blocked_pages b
                WHERE r.family!='real' AND b.parent_page=r.parent_page)
            AND NOT EXISTS(SELECT 1 FROM image_conflicts c WHERE
                c.family=r.family AND c.element=r.element AND c.image_sha=r.image_sha)
            AND NOT EXISTS(SELECT 1 FROM identity_conflicts c WHERE
                c.family=r.family AND c.element=r.element AND c.record_id=r.record_id)
          ) WHERE duplicate_rank=1;
        CREATE UNIQUE INDEX candidate_id ON candidates(id);
        CREATE TABLE common_pages AS SELECT r.record_id FROM records r
          JOIN candidates c ON c.id=r.id
          WHERE r.family='synthetic' AND EXISTS(
            SELECT 1 FROM records e JOIN candidates ce ON ce.id=e.id
            WHERE e.family='elements' AND e.element='layout' AND e.parent_page=r.record_id
          );
        CREATE UNIQUE INDEX common_page_id ON common_pages(record_id);
        CREATE TABLE real_synth_overlap AS SELECT r.id FROM records r
          JOIN candidates c ON c.id=r.id WHERE r.family='real' AND EXISTS(
            SELECT 1 FROM records s JOIN candidates cs ON cs.id=s.id
            JOIN common_pages p ON p.record_id=s.record_id
            WHERE s.family='synthetic' AND s.element=r.element AND s.image_sha=r.image_sha
          );
        CREATE UNIQUE INDEX real_synth_overlap_id ON real_synth_overlap(id);
        CREATE TABLE selected(arm INTEGER,rid INTEGER,PRIMARY KEY(arm,rid));
        INSERT INTO selected SELECT 0,r.id FROM records r JOIN candidates c ON c.id=r.id
          WHERE (r.family='real' AND NOT EXISTS(
            SELECT 1 FROM real_synth_overlap o WHERE o.id=r.id)) OR (r.family='synthetic' AND
            EXISTS(SELECT 1 FROM common_pages p WHERE p.record_id=r.record_id));
        INSERT INTO selected SELECT 1,r.id FROM records r JOIN candidates c ON c.id=r.id
          WHERE r.family='synthetic' AND
            EXISTS(SELECT 1 FROM common_pages p WHERE p.record_id=r.record_id);
        INSERT INTO selected SELECT 2,r.id FROM records r JOIN candidates c ON c.id=r.id
          WHERE (r.family='synthetic' AND
            EXISTS(SELECT 1 FROM common_pages p WHERE p.record_id=r.record_id))
          OR (r.family='elements' AND
            EXISTS(SELECT 1 FROM common_pages p WHERE p.record_id=r.parent_page));
        CREATE TABLE plan(rid INTEGER,arm INTEGER,bucket INTEGER,repeat INTEGER);
    """)
    report = {"audit_manifest_sha256": source_manifests,
              "common_synthetic_pages": db.execute("SELECT COUNT(*) FROM common_pages").fetchone()[0],
              "blocked_real_documents": db.execute("SELECT COUNT(*) FROM blocked_docs").fetchone()[0],
              "blocked_synthetic_pages": db.execute("SELECT COUNT(*) FROM blocked_pages").fetchone()[0],
              "image_conflict_groups": db.execute("SELECT COUNT(*) FROM image_conflicts").fetchone()[0],
              "identity_conflict_groups": db.execute("SELECT COUNT(*) FROM identity_conflicts").fetchone()[0],
              "real_rows_excluded_to_preserve_common_synthetic_inputs": db.execute(
                  "SELECT COUNT(*) FROM real_synth_overlap").fetchone()[0],
              "source_status_counts": list(db.execute(
                  "SELECT family,element,status,COUNT(*) FROM records GROUP BY family,element,status")),
              "arms": {}}
    assert report["common_synthetic_pages"] > 0
    common_ids = {v[0] for v in db.execute("SELECT record_id FROM common_pages")}
    for arm, name in enumerate(ARMS):
        arm_pages = {v[0] for v in db.execute(
            "SELECT r.record_id FROM records r JOIN selected s ON s.rid=r.id "
            "WHERE s.arm=? AND r.family='synthetic'", (arm,))}
        assert arm_pages == common_ids, (name, "common whole-page inputs changed")
        ids = [v[0] for v in db.execute("SELECT rid FROM selected WHERE arm=? ORDER BY rid", (arm,))]
        plan = balanced_plan(ids)
        db.executemany("INSERT INTO plan VALUES (?,?,?,?)", ((rid, arm, b, r) for rid, b, r in plan))
        task_counts = dict(db.execute(
            "SELECT r.element,COUNT(*) FROM records r JOIN selected s ON s.rid=r.id "
            "WHERE s.arm=? GROUP BY r.element", (arm,)))
        totals = db.execute(
            "SELECT SUM(target_tokens),SUM(visual_tokens),MAX(length_upper) FROM records r "
            "JOIN selected s ON s.rid=r.id WHERE s.arm=?", (arm,)).fetchone()
        report["arms"][name] = {"unique_rows": len(ids), "training_rows": len(plan),
                               "tail_repeats": len(plan) - len(ids), "task_counts": task_counts,
                               "optimizer_steps": len(plan) // GLOBAL_BATCH,
                               "target_tokens_estimate": totals[0], "visual_tokens_upper": totals[1],
                               "max_length_upper": totals[2]}
        print("PLAN_READY", name, report["arms"][name], flush=True)
    db.execute("CREATE INDEX plan_record ON plan(rid)")
    db.commit()
    db.close()
    return report


def source_fragments(task):
    database, source_id, output = task
    pa.set_cpu_count(1)
    out = Path(output)
    folder = out / "fragments" / f"source-{source_id:04d}"
    done = folder / "DONE.json"
    if done.exists():
        result = json.loads(done.read_text())
        for item in result:
            assert file_sha(out / item["path"]) == item["sha256"]
        return result
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    path = db.execute("SELECT path FROM sources WHERE id=?", (source_id,)).fetchone()[0]
    assignments = collections.defaultdict(list)
    query = """SELECT r.row,p.arm,p.bucket,p.repeat,r.record_id,r.image_sha,r.target_sha
               FROM records r JOIN plan p ON p.rid=r.id WHERE r.source_id=? ORDER BY r.row"""
    for row in db.execute(query, (source_id,)):
        assignments[row[0]].append(row[1:])
    db.close()
    if not assignments:
        atomic_json(done, [])
        return []
    writers, buffers, counts, paths = {}, collections.defaultdict(list), collections.Counter(), {}
    observed = 0
    row_index = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
        for row in batch.to_pylist():
            destinations = assignments.get(row_index)
            row_index += 1
            if not destinations:
                continue
            observed += 1
            _, _, _, rid, image_sha, target_sha = destinations[0]
            assert row["record_id"] == rid
            image = row["images"][0]["bytes"]
            target = row["messages"][1]["content"].strip()
            prompt = row["messages"][0]["content"].strip()
            assert prompt == PROMPTS[row["element"]], (path, row_index, "task prompt changed")
            assert hashlib.sha256(image).hexdigest() == image_sha, (path, row_index, "image changed")
            assert hashlib.sha256(target.encode()).hexdigest() == target_sha, (path, row_index, "target changed")
            base = {"record_id": rid, "source_record_id": rid, "is_tail_repeat": False,
                    "element": row["element"], "images": row["images"],
                    "messages": [{"role": "user", "content": prompt},
                                 {"role": "assistant", "content": target}]}
            for arm, bucket, repeat, *_ in destinations:
                key = (arm, bucket)
                if key not in writers:
                    dest = folder / f"{ARMS[arm]}-bucket-{bucket}.parquet"
                    paths[key] = dest
                    writers[key] = pq.ParquetWriter(str(dest) + ".tmp", TRAIN_SCHEMA, compression="zstd")
                rec = dict(base)
                rec["occurrence_id"] = f"{arm}:{source_id}:{row_index - 1}:{repeat}"
                if repeat:
                    rec["record_id"] += f":sdd-{arm}-tail-{repeat}"
                    rec["is_tail_repeat"] = True
                buffers[key].append(rec)
                counts[key] += 1
                if len(buffers[key]) >= 32:
                    writers[key].write_table(pa.Table.from_pylist(buffers[key], schema=TRAIN_SCHEMA), row_group_size=8)
                    buffers[key].clear()
    assert observed == len(assignments), (path, observed, len(assignments))
    result = []
    for key, writer in writers.items():
        if buffers[key]:
            writer.write_table(pa.Table.from_pylist(buffers[key], schema=TRAIN_SCHEMA), row_group_size=8)
        writer.close()
        dest = paths[key]
        Path(str(dest) + ".tmp").replace(dest)
        assert pq.ParquetFile(dest).metadata.num_rows == counts[key]
        result.append({"arm": key[0], "bucket": key[1], "path": str(dest.relative_to(out)),
                       "rows": counts[key], "sha256": file_sha(dest)})
    atomic_json(done, result)
    return result


def iter_rows(path, seed=SEED):
    # Independent row windows break page-local layout/crop runs before the
    # remaining-count merge, without holding an entire image shard in memory.
    rng = random.Random(seed)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
        rows = batch.to_pylist()
        rng.shuffle(rows)
        yield from rows


def finish_bucket(task):
    arm, bucket, fragments, output = task
    pa.set_cpu_count(1)
    out = Path(output)
    name = ARMS[arm]
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    done = out / f"{name}.bucket-{bucket}.json"
    if done.exists():
        result = json.loads(done.read_text())
        for part in result["files"]:
            assert file_sha(out / part["path"]) == part["sha256"]
        return result
    pieces = sorted(fragments, key=lambda v: v["path"])
    weights = RemainingWeights([v["rows"] for v in pieces])
    rows = weights.total
    assert rows > 0 and rows % SHARDS_PER_BUCKET == 0
    per_shard = rows // SHARDS_PER_BUCKET
    readers = [iter_rows(out / v["path"], SEED + arm * 1009 + bucket * 104729 + i * 7919)
               for i, v in enumerate(pieces)]
    rng = random.Random(SEED + arm * 1009 + bucket * 104729)
    counts, repeats, files = collections.Counter(), 0, []
    for part in range(SHARDS_PER_BUCKET):
        dest = folder / f"part-{bucket * SHARDS_PER_BUCKET + part:04d}.parquet"
        writer = pq.ParquetWriter(str(dest) + ".tmp", TRAIN_SCHEMA, compression="zstd")
        buffer = []
        for _ in range(per_shard):
            index = weights.pick(rng.randrange(weights.total))
            row = next(readers[index])
            weights.add(index, -1)
            buffer.append(row)
            counts[row["element"]] += 1
            repeats += int(row["is_tail_repeat"])
            if len(buffer) >= 32:
                writer.write_table(pa.Table.from_pylist(buffer, schema=TRAIN_SCHEMA), row_group_size=8)
                buffer.clear()
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer, schema=TRAIN_SCHEMA), row_group_size=8)
        writer.close()
        Path(str(dest) + ".tmp").replace(dest)
        assert pq.ParquetFile(dest).metadata.num_rows == per_shard
        files.append({"path": str(dest.relative_to(out)), "rows": per_shard,
                      "bytes": dest.stat().st_size, "sha256": file_sha(dest)})
    assert weights.total == 0
    for reader in readers:
        assert next(reader, None) is None, "fragment contains unaccounted rows"
    result = {"arm": name, "bucket": bucket, "rows": rows, "tail_repeats": repeats,
              "task_counts": dict(counts), "files": files}
    atomic_json(done, result)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    assert os.path.ismount("/mnt/wangbin02-jfs"), "JFS is not mounted"
    root, out, run = Path(args.root), Path(args.out), Path(args.run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "MANIFEST.json").exists():
        raise ValueError("published recipe directory is immutable; choose a new output version")
    spec = {"code_sha256": file_sha(__file__), "input_root": str(root), "seed": SEED,
            "global_batch": GLOBAL_BATCH, "buckets": BUCKETS, "shards_per_bucket": SHARDS_PER_BUCKET,
            "audit_sha256": {f: file_sha(root / ("audit_" + f) / "MANIFEST.json")
                             for f in ("real", "synthetic", "elements")}}
    sp = out / "BUILD_SPEC.json"
    if sp.exists():
        assert json.loads(sp.read_text()) == spec, "frozen build identity changed"
    else:
        atomic_json(sp, spec)
    with tempfile.TemporaryDirectory(prefix="sdd-recipes-", dir="/dev/shm") as tmp:
        database = Path(tmp) / "PLAN.sqlite"
        plan_path = out / "PLAN.json"
        if plan_path.exists():
            report = json.loads(plan_path.read_text())
            assert file_sha(out / "PLAN.sqlite") == report["database_sha256"]
            shutil.copyfile(out / "PLAN.sqlite", database)
        else:
            report = build_metadata(root, database)
            report["database_sha256"] = file_sha(database)
            shutil.copyfile(database, out / "PLAN.sqlite.tmp")
            (out / "PLAN.sqlite.tmp").replace(out / "PLAN.sqlite")
            atomic_json(plan_path, report)
        atomic_json(run / "recipe_plan.json", report)
        db = sqlite3.connect(database)
        sources = [v[0] for v in db.execute("SELECT id FROM sources ORDER BY id")]
        db.close()
        fragments = []
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            pending = [pool.submit(source_fragments, (str(database), sid, str(out))) for sid in sources]
            for i, future in enumerate(as_completed(pending), 1):
                fragments.extend(future.result())
                atomic_json(run / "recipe_progress.json", {"stage": "filter_materialize", "done": i, "total": len(sources)})
                print("SOURCE_DONE", i, len(sources), flush=True)
        tasks = [(a, b, [v for v in fragments if v["arm"] == a and v["bucket"] == b], str(out))
                 for a in range(len(ARMS)) for b in range(BUCKETS)]
        final = []
        with ProcessPoolExecutor(max_workers=min(8, args.workers), mp_context=multiprocessing.get_context("spawn")) as pool:
            for i, result in enumerate(pool.map(finish_bucket, tasks), 1):
                final.append(result)
                atomic_json(run / "recipe_progress.json", {"stage": "mix_equal_shards", "done": i, "total": len(tasks)})
                print("BUCKET_DONE", result["arm"], result["bucket"], flush=True)
        report["spec"] = spec
        for name in ARMS:
            arm = report["arms"][name]
            buckets = [v for v in final if v["arm"] == name]
            assert sum(v["rows"] for v in buckets) == arm["training_rows"]
            assert sum(v["tail_repeats"] for v in buckets) == arm["tail_repeats"]
            arm["files"] = sorted([f for v in buckets for f in v["files"]], key=lambda f: f["path"])
            assert len(arm["files"]) == BUCKETS * SHARDS_PER_BUCKET
            assert len({v["rows"] for v in arm["files"]}) == 1
            arm["bytes"] = sum(v["bytes"] for v in arm["files"])
        report["status"] = "frozen"
        report["limitations"] = [
            "One nominal pass; up to 255 explicit repeats per recipe align distributed tails.",
            "Equal shards are mixed across sources, not an unconstrained permutation of all image payloads.",
            "Exact image/text and known document identities checked; unknown source-document relations remain unproven.",
            "Sequence lengths use calibrated chat tokens plus conservative visual bounds, not full processor execution on every row.",
        ]
        atomic_json(out / "MANIFEST.json", report)
        atomic_json(run / "recipes_frozen.json", report)
        print("RECIPES_FROZEN", {k: v["unique_rows"] for k, v in report["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
