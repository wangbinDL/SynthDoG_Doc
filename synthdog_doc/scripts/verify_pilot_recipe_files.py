"""Verify final recipe files against the immutable selection plan before SFT.

All occurrence identities, labels and file hashes are checked. Image payloads
are sampled deterministically in each shard; the report states that boundary.
Run the large read on a CPU worker. Per-bucket metadata stays bounded and the
SQLite working copy lives in tmpfs, while all durable assets remain on JFS.
"""
import argparse
import bisect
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

from freeze_pilot_recipes import ARMS, BUCKETS, PROMPTS, SHARDS_PER_BUCKET, TRAIN_SCHEMA
from prepare_pilot_synthetic import file_sha

METADATA_COLUMNS = ["record_id", "source_record_id", "occurrence_id", "element",
                    "is_tail_repeat", "messages"]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def sample_positions(rows, count, seed):
    if rows <= 0 or count <= 0:
        raise ValueError("positive row and image-sample counts are required")
    count = min(rows, max(count, 2))
    selected = {0, rows - 1}
    rng = random.Random(seed)
    while len(selected) < count:
        selected.add(rng.randrange(rows))
    return selected


def check_recipe_budget(recipe):
    fields = ["training_rows", "unique_rows", "tail_repeats", "optimizer_steps"]
    if any(type(recipe[field]) is not int for field in fields):
        raise ValueError("recipe budgets must be integers")
    rows, unique, repeats, steps = (recipe[field] for field in fields)
    if (unique <= 0 or rows != unique + repeats or not 0 <= repeats <= 255 or
            rows % 256 or steps != rows // 256):
        raise ValueError("recipe must be one pass, at most 255 repeats, and GBS256 aligned")


def load_prompt_contract(path, expected_sha):
    if file_sha(path) != expected_sha:
        raise ValueError("audited prompt contract hash changed")
    audit = json.loads(Path(path).read_text())
    prompts, hashes = {}, {}
    for row in audit["prompts"]:
        task, prompt = row["element"], row["prompt"]
        actual = hashlib.sha256(prompt.encode()).hexdigest()
        if task in prompts or actual != row["sha256"]:
            raise ValueError("invalid audited prompt identity")
        prompts[task], hashes[task] = prompt, actual
    if prompts != PROMPTS:
        raise ValueError("producer prompts differ from the audited prompt contract")
    return hashes


def expected_bucket(database, arm, bucket):
    expected = {}
    with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as db:
        rows = db.execute("""
            SELECT r.source_id,r.row,p.repeat,r.record_id,r.element,r.image_sha,r.target_sha
            FROM plan p JOIN records r ON r.id=p.rid WHERE p.arm=? AND p.bucket=?
        """, (arm, bucket))
        for source, row, repeat, rid, task, image_sha, target_sha in rows:
            oid = f"{arm}:{source}:{row}:{repeat}"
            if oid in expected:
                raise ValueError("duplicate occurrence in frozen PLAN")
            expected[oid] = (rid, task, repeat, image_sha, target_sha)
    return expected


def verify_image_samples(parquet, samples):
    ends, total = [], 0
    for group in range(parquet.num_row_groups):
        rows = parquet.metadata.row_group(group).num_rows
        if rows > 8:
            raise ValueError("frozen image row groups must contain at most eight rows")
        total += rows
        ends.append(total)
    groups = collections.defaultdict(list)
    for index, expected in samples.items():
        group = bisect.bisect_right(ends, index)
        start = 0 if group == 0 else ends[group - 1]
        groups[group].append((index - start, expected))
    evidence = []
    for group, checks in groups.items():
        rows = parquet.read_row_group(
            group, columns=["images", "occurrence_id"], use_threads=False).to_pylist()
        for index, (oid, image_sha) in checks:
            value = rows[index]
            images = value["images"]
            if (value["occurrence_id"] != oid or len(images) != 1 or
                    not isinstance(images[0]["bytes"], bytes)):
                raise ValueError(f"sampled image payload differs from PLAN: {oid}")
            observed_sha = hashlib.sha256(images[0]["bytes"]).hexdigest()
            if observed_sha != image_sha:
                raise ValueError(f"sampled image payload differs from PLAN: {oid}")
            evidence.append({"occurrence_id": oid, "row_group": group, "index_in_group": index,
                             "expected_sha256": image_sha, "observed_sha256": observed_sha})
    return evidence


def verify_bucket(task):
    root, database, arm, bucket, files, sample_count, require_mixed = task
    root = Path(root)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    expected = expected_bucket(database, arm, bucket)
    expected_rows = len(expected)
    if not expected_rows:
        raise ValueError("empty planned bucket")
    available_sources = {oid.split(":")[1] for oid in expected}
    minimum_sources = min(2, len(available_sources)) if require_mixed else 1
    counts, unique_counts = collections.Counter(), collections.Counter()
    repeats, sampled, checked_files = 0, 0, []
    for part in files:
        path = root / part["path"]
        before = path.stat()
        if before.st_size != part["bytes"] or file_sha(path) != part["sha256"]:
            raise ValueError(f"frozen file bytes changed: {path}")
        parquet = pq.ParquetFile(path)
        if not parquet.schema_arrow.equals(TRAIN_SCHEMA, check_metadata=False):
            raise ValueError(f"training schema changed: {path}")
        if parquet.metadata.num_rows != part["rows"]:
            raise ValueError(f"manifest row count changed: {path}")
        selected = sample_positions(part["rows"], sample_count,
                                    f"sdd-recipe-image-v1:{part['path']}")
        samples, index = {}, 0
        source_counts, shard_tasks = collections.Counter(), collections.Counter()
        for batch in parquet.iter_batches(columns=METADATA_COLUMNS, batch_size=256,
                                          use_threads=False):
            for row in batch.to_pylist():
                oid = row["occurrence_id"]
                planned = expected.pop(oid, None)
                if planned is None:
                    raise ValueError(f"duplicate or unexpected occurrence: {oid}")
                rid, task_name, repeat, image_sha, target_sha = planned
                expected_id = rid + (f":sdd-{arm}-tail-{repeat}" if repeat else "")
                if (row["record_id"] != expected_id or row["source_record_id"] != rid or
                        row["element"] != task_name or type(row["is_tail_repeat"]) is not bool or
                        row["is_tail_repeat"] != bool(repeat)):
                    raise ValueError(f"occurrence metadata differs from PLAN: {oid}")
                messages = row["messages"]
                if (len(messages) != 2 or messages[0]["role"] != "user" or
                        messages[1]["role"] != "assistant" or
                        messages[0]["content"] != PROMPTS[task_name] or
                        hashlib.sha256(messages[1]["content"].encode()).hexdigest() != target_sha):
                    raise ValueError(f"prompt or target differs from PLAN: {oid}")
                if index in selected:
                    samples[index] = (oid, image_sha)
                counts[task_name] += 1
                source_counts[oid.split(":")[1]] += 1
                shard_tasks[task_name] += 1
                repeats += bool(repeat)
                if not repeat:
                    unique_counts[task_name] += 1
                index += 1
        if index != part["rows"] or set(samples) != selected:
            raise ValueError(f"incomplete metadata readback: {path}")
        image_evidence = verify_image_samples(parquet, samples)
        if len(source_counts) < minimum_sources:
            raise ValueError(f"final shard does not mix available source shards: {path}")
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"training file changed while being verified: {path}")
        sampled += len(samples)
        checked_files.append({"path": part["path"], "sha256": part["sha256"],
                              "rows": index, "sampled_image_rows": len(samples),
                              "image_samples": image_evidence, "source_shard_counts": dict(source_counts),
                              "task_counts": dict(shard_tasks)})
        print("RECIPE_FILE_VERIFIED", part["path"], index, flush=True)
    if expected or sum(counts.values()) != expected_rows:
        raise ValueError(f"missing planned occurrences: {ARMS[arm]} bucket={bucket} missing={len(expected)}")
    return {"arm": ARMS[arm], "bucket": bucket, "rows": expected_rows,
            "tail_repeats": repeats, "task_counts": dict(counts),
            "unique_task_counts": dict(unique_counts), "sampled_image_rows": sampled,
            "files": checked_files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--image-samples-per-shard", type=int, default=8)
    ap.add_argument("--prompt-contract", required=True, type=Path)
    ap.add_argument("--prompt-contract-sha256", required=True)
    args = ap.parse_args()
    if not os.path.ismount("/mnt/wangbin02-jfs"):
        raise ValueError("JFS is not mounted")
    if not 1 <= args.workers <= 4 or args.image_samples_per_shard != 8:
        raise ValueError("use one to four workers and exactly eight image samples per shard")
    prompt_hashes = load_prompt_contract(args.prompt_contract, args.prompt_contract_sha256)
    manifest_path = args.recipe / "MANIFEST.json"
    manifest_sha = file_sha(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "frozen" or set(manifest["arms"]) != set(ARMS):
        raise ValueError("three-arm recipe is not frozen")
    if file_sha(args.recipe / "PLAN.sqlite") != manifest["database_sha256"]:
        raise ValueError("immutable PLAN hash changed")
    with tempfile.TemporaryDirectory(prefix="sdd-final-data-", dir="/dev/shm") as tmp:
        database = Path(tmp) / "PLAN.sqlite"
        shutil.copyfile(args.recipe / "PLAN.sqlite", database)
        if file_sha(database) != manifest["database_sha256"]:
            raise ValueError("working PLAN copy differs")
        # This is a disposable metadata copy; do not edit the immutable PLAN.
        with sqlite3.connect(database) as db:
            db.execute("CREATE INDEX IF NOT EXISTS verifier_bucket ON plan(arm,bucket)")
        tasks = []
        for arm, name in enumerate(ARMS):
            recipe = manifest["arms"][name]
            check_recipe_budget(recipe)
            files = sorted(recipe["files"], key=lambda f: f["path"])
            expected_paths = [f"{name}/part-{part:04d}.parquet"
                              for part in range(BUCKETS * SHARDS_PER_BUCKET)]
            actual_paths = sorted(str(p.relative_to(args.recipe))
                                  for p in (args.recipe / name).glob("*.parquet"))
            if ([f["path"] for f in files] != expected_paths or actual_paths != expected_paths or
                    list((args.recipe / name).glob("*.jsonl"))):
                raise ValueError(f"missing, repeated or unexpected training shards: {name}")
            if (sum(f["rows"] for f in files) != recipe["training_rows"] or
                    len({f["rows"] for f in files}) != 1):
                raise ValueError(f"unequal or incomplete shard budgets: {name}")
            for bucket in range(BUCKETS):
                start = bucket * SHARDS_PER_BUCKET
                tasks.append((str(args.recipe), str(database), arm, bucket,
                              files[start:start + SHARDS_PER_BUCKET], args.image_samples_per_shard, True))
        results = []
        with ProcessPoolExecutor(max_workers=args.workers,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(verify_bucket, task) for task in tasks]
            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                atomic_json(args.out.with_suffix(".progress.json"), {
                    "completed_buckets": len(results), "total_buckets": len(tasks),
                    "last_arm": result["arm"], "last_bucket": result["bucket"]})
        arms = {}
        for name in ARMS:
            parts = [r for r in results if r["arm"] == name]
            unique_counts = collections.Counter()
            for part in parts:
                unique_counts.update(part["unique_task_counts"])
            rows = sum(p["rows"] for p in parts)
            repeats = sum(p["tail_repeats"] for p in parts)
            recipe = manifest["arms"][name]
            if (rows != recipe["training_rows"] or repeats != recipe["tail_repeats"] or
                    rows - repeats != recipe["unique_rows"] or
                    dict(unique_counts) != recipe["task_counts"]):
                raise ValueError(f"verified population differs from recipe summary: {name}")
            arms[name] = {"rows": rows, "unique_rows": rows - repeats,
                          "tail_repeats": repeats, "unique_task_counts": dict(unique_counts),
                          "optimizer_steps": recipe["optimizer_steps"], "global_batch": 256,
                          "sampled_image_rows": sum(p["sampled_image_rows"] for p in parts),
                          "buckets": sorted(parts, key=lambda p: p["bucket"])}
    if file_sha(manifest_path) != manifest_sha:
        raise ValueError("recipe manifest changed during verification")
    report = {"status": "recipe_files_verified", "recipe": str(args.recipe),
              "recipe_manifest_sha256": manifest_sha,
              "plan_sha256": manifest["database_sha256"], "arms": arms,
              "code_sha256": file_sha(__file__),
              "workers": args.workers, "image_samples_per_shard": args.image_samples_per_shard,
              "audited_prompt_contract_sha256": args.prompt_contract_sha256,
              "prompt_sha256": prompt_hashes,
              "all_occurrence_keys_and_labels_verified": True,
              "all_frozen_file_hashes_verified": True,
              "all_image_payloads_individually_verified": False,
              "source_mixing_rule": "At least two source shards in each final shard when available in its bucket.",
              "image_readback": "Deterministic samples per final shard; not a full image decode audit."}
    atomic_json(args.out, report)
    print("SDD_RECIPE_FILES_VERIFIED", {n: a["rows"] for n, a in arms.items()}, flush=True)


if __name__ == "__main__":
    main()
