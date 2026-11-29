"""Verify the union of successful microbatches against a frozen recipe plan.

Only metadata is read. Execute the full check on a JFS CPU worker after training;
the SQLite comparison lives in tmpfs and rejects cross-rank duplicates as well
as equal-sized but different populations. A finished trace is not a checkpoint
integrity claim: checkpoint probing is a separate required acceptance step.
"""
import argparse
import collections
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def expected_from_plan(database, arm_index):
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        query = """SELECT r.source_id,r.row,p.repeat,r.element
                   FROM plan p JOIN records r ON r.id=p.rid WHERE p.arm=?"""
        for source, row, repeat, task in db.execute(query, (arm_index,)):
            yield f"{arm_index}:{source}:{row}:{repeat}", task, int(bool(repeat))


def expected_from_fixture(folder):
    # Smoke data has repeated source examples but distinct planned occurrences.
    import pyarrow.parquet as pq

    for path in sorted(Path(folder).glob("part-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
                columns=["occurrence_id", "element", "is_tail_repeat"], batch_size=4096):
            for row in batch.to_pylist():
                yield row["occurrence_id"], row["element"], int(row["is_tail_repeat"])


def verify(expected, trace_dir, expected_rows, expected_steps, world_size, database):
    if expected_rows <= 0 or expected_rows % world_size:
        raise ValueError("invalid distributed row budget")
    trace_dir = Path(trace_dir)
    expected_ranks = set(range(world_size))
    actual_summaries = {int(p.name.split("rank", 1)[1].split(".", 1)[0])
                        for p in trace_dir.glob("consumption.rank*.json")}
    if actual_summaries != expected_ranks:
        raise ValueError("missing or unexpected rank completion summaries")
    with sqlite3.connect(database) as db:
        db.executescript("""
            PRAGMA journal_mode=OFF;
            PRAGMA synchronous=OFF;
            CREATE TABLE expected(id TEXT PRIMARY KEY,task TEXT,repeat INTEGER);
            CREATE TABLE observed(id TEXT PRIMARY KEY,task TEXT,repeat INTEGER,rank INTEGER);
        """)
        try:
            db.executemany("INSERT INTO expected VALUES (?,?,?)", expected)
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate occurrence in frozen plan") from exc
        if db.execute("SELECT COUNT(*) FROM expected").fetchone()[0] != expected_rows:
            raise ValueError("plan count differs from frozen manifest")
        db.commit()
        ranks = []
        for rank in sorted(expected_ranks):
            summary = json.loads((trace_dir / f"consumption.rank{rank}.json").read_text())
            trace = trace_dir / f"consumed.rank{rank}.jsonl.gz"
            if summary["rank"] != rank or summary["status"] != "consumption_complete":
                raise ValueError(f"rank {rank}: invalid completion summary")
            if summary["global_step"] != expected_steps:
                raise ValueError(f"rank {rank}: incomplete optimizer budget")
            if file_sha(trace) != summary["sha256"]:
                raise ValueError(f"rank {rank}: trace hash changed")
            counts, rows, tokens, repeats = collections.Counter(), 0, 0, 0
            with gzip.open(trace, "rt", encoding="utf-8") as stream:
                for line in stream:
                    value = json.loads(line)
                    if not isinstance(value["id"], str) or not value["id"]:
                        raise ValueError(f"rank {rank}: missing occurrence ID")
                    if type(value["repeat"]) is not bool or type(value["supervised_tokens"]) is not int:
                        raise ValueError(f"rank {rank}: invalid trace types")
                    if value["supervised_tokens"] <= 0:
                        raise ValueError(f"rank {rank}: empty supervision")
                    try:
                        db.execute("INSERT INTO observed VALUES (?,?,?,?)",
                                   (value["id"], value["task"], int(value["repeat"]), rank))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"duplicate occurrence across training ranks: {value['id']}") from exc
                    rows += 1
                    counts[value["task"]] += 1
                    tokens += value["supervised_tokens"]
                    repeats += value["repeat"]
            measured = {"rows": rows, "unique_occurrences": rows, "task_counts": dict(counts),
                        "supervised_tokens": tokens, "tail_repeats": repeats}
            if rows != expected_rows // world_size:
                raise ValueError(f"rank {rank}: incomplete per-rank budget")
            for key, value in measured.items():
                if summary[key] != value:
                    raise ValueError(f"rank {rank}: summary disagrees with trace: {key}")
            db.commit()
            ranks.append({"rank": rank, **measured, "sha256": summary["sha256"]})
        mismatches = db.execute("""
            SELECT COUNT(*) FROM expected e LEFT JOIN observed o ON o.id=e.id
            WHERE o.id IS NULL OR o.task!=e.task OR o.repeat!=e.repeat
        """).fetchone()[0]
        unexpected = db.execute("""
            SELECT COUNT(*) FROM observed o LEFT JOIN expected e ON e.id=o.id WHERE e.id IS NULL
        """).fetchone()[0]
        if mismatches or unexpected:
            raise ValueError(f"training population differs from plan: mismatch={mismatches}, unexpected={unexpected}")
        return {"status": "consumption_verified", "rows": expected_rows,
                "unique_occurrences": expected_rows, "world_size": world_size,
                "optimizer_steps": expected_steps,
                "supervised_tokens": sum(r["supervised_tokens"] for r in ranks),
                "task_counts": dict(db.execute("SELECT task,COUNT(*) FROM observed GROUP BY task")),
                "tail_repeats": sum(r["tail_repeats"] for r in ranks), "ranks": ranks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--world-size", type=int, required=True)
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not os.path.ismount("/mnt/wangbin02-jfs"):
        raise ValueError("JFS is not mounted")
    manifest_path = args.recipe / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "frozen":
        raise ValueError("recipe is not frozen")
    recipe = manifest["arms"][args.arm]
    with tempfile.TemporaryDirectory(prefix="sdd-consumption-", dir="/dev/shm") as tmp:
        root = Path(tmp)
        if args.fixture:
            if manifest.get("purpose") not in {
                "diagnostic_smoke_only", "long_sequence_and_task_diagnostic_only"
            }:
                raise ValueError("fixture mode requires a diagnostic recipe")
            expected = expected_from_fixture(args.recipe)
            plan_sha = None
        else:
            from freeze_pilot_recipes import ARMS

            plan = root / "PLAN.sqlite"
            shutil.copyfile(args.recipe / "PLAN.sqlite", plan)
            plan_sha = file_sha(plan)
            if plan_sha != manifest["database_sha256"]:
                raise ValueError("recipe plan hash changed")
            expected = expected_from_plan(plan, ARMS.index(args.arm))
        report = verify(expected, args.trace_dir, recipe["training_rows"], recipe["optimizer_steps"],
                        args.world_size, root / "comparison.sqlite")
    report.update(recipe_manifest_sha256=file_sha(manifest_path), plan_sha256=plan_sha,
                  arm=args.arm, trace_dir=str(args.trace_dir), diagnostic=bool(args.fixture))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    temporary.replace(args.out)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
