"""Join accepted, completed training reads to the language and type of their source page.

Run on a CPU worker. Reads metadata, the immutable recipe and the compressed
training logs. A real five-task example has no synthetic page label. Only the
original Markdown pages count toward distinct synthetic pages; layout and
recognition examples can refer to the same page many times.
"""

import argparse
import gzip
import hashlib
import io
import json
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path


ARMS = ("A_real_synth", "B_synth", "C_synth_elements")
TASKS = {"markdown", "layout", "text", "table", "formula"}


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"changed input: {path.name}")
    return json.loads(raw)


def source_labels(db, mix, index):
    pages = dict.fromkeys(
        p for (p,) in db.execute("SELECT record_id FROM common_pages")
    )
    require(
        len(pages) == mix["unique_training_pages"] > 0,
        "different common page population",
    )
    counts = Counter()
    for name, expected in mix["index_sha256"].items():
        require(
            Path(name).name == name and name.endswith(".jsonl"), "invalid index name"
        )
        raw = (index / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, "generator index changed")
        for line in io.BytesIO(raw):
            r = json.loads(line)
            page = r["record_id"]
            if page not in pages:
                continue
            label = r["lang"], r["doc_type"]
            require(
                pages[page] is None
                and page == "sdd:" + r["source_kind"] + ":" + r["name"]
                and label[1] in mix["pages"][label[0]],
                "duplicate or foreign generator page",
            )
            pages[page] = label
            counts[label] += 1
    require(
        all(pages.values())
        and counts
        == Counter(
            {(lang, t): n for lang, g in mix["pages"].items() for t, n in g.items()}
        ),
        "source language/type margins do not match the accepted page inventory",
    )
    return pages


def occurrences(db, arm, pages, recipe):
    idx = ARMS.index(arm)
    sql = """SELECT r.source_id,r.row,p.repeat,r.family,r.element,r.record_id,r.parent_page
             FROM plan p JOIN records r ON r.id=p.rid WHERE p.arm=?"""
    entries, groups, originals, counts = {}, {}, set(), Counter()
    for src, row, repeat, family, task, rid, parent in db.execute(sql, (idx,)):
        require(
            type(repeat) is int and repeat >= 0 and task in TASKS,
            "invalid planned occurrence",
        )
        if family == "real" and arm == ARMS[0]:
            lang = kind = None
        elif family == "synthetic" and task == "markdown":
            lang, kind = pages[rid]
            if not repeat:
                require(rid not in originals, "duplicate original Markdown page")
                originals.add(rid)
        elif family == "elements" and task != "markdown" and arm == ARMS[2]:
            lang, kind = pages[parent]
        else:
            raise ValueError(f"unexpected training source/task: {family}/{task}")
        key = f"{idx}:{src}:{row}:{repeat}"
        require(key not in entries, "duplicate planned occurrence ID")
        g = (family, task, lang, kind, bool(repeat))
        entries[key] = groups.setdefault(g, g)
        if not repeat:
            counts[task] += 1
    require(
        originals == pages.keys()
        and counts == recipe["task_counts"]
        and sum(counts.values()) == recipe["unique_rows"]
        and len(entries)
        == recipe["training_rows"]
        == sum(counts.values()) + recipe["tail_repeats"],
        "source population differs from the frozen recipe",
    )
    return entries


def consume(entries, traces, c, world):
    require(
        c["status"] == "consumption_verified"
        and c["world_size"] == world == len(c["ranks"])
        and {r["rank"] for r in c["ranks"]} == set(range(world))
        and {p.name for p in traces.glob("consumed.rank*.jsonl.gz")}
        == {f"consumed.rank{rank}.jsonl.gz" for rank in range(world)},
        "different rank set",
    )
    buckets, all_tasks, rows, total, tail = {}, Counter(), 0, 0, 0
    for r in c["ranks"]:
        rank = r["rank"]
        raw = (traces / f"consumed.rank{rank}.jsonl.gz").read_bytes()
        require(
            hashlib.sha256(raw).hexdigest() == r["sha256"],
            f"accepted rank {rank} trace changed",
        )
        tasks, n, tokens, repeats = Counter(), 0, 0, 0
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as stream:
            for line in stream:
                v = json.loads(line)
                group = entries.pop(v["id"], None)
                require(group is not None, "unknown or duplicate actual occurrence ID")
                src, task, lang, kind, repeated = group
                t = v["supervised_tokens"]
                require(
                    v["task"] == task
                    and type(t) is int
                    and t > 0
                    and v["repeat"] is repeated,
                    "actual task, repeat or token count disagrees",
                )
                bucket = buckets.setdefault((src, task, lang, kind), [0, 0, 0])
                bucket[0] += 1
                bucket[1] += repeated
                bucket[2] += t
                n += 1
                repeats += repeated
                tokens += t
                tasks[task] += 1
        require(
            (n, n, tokens, repeats, tasks)
            == (
                r["rows"],
                r["unique_occurrences"],
                r["supervised_tokens"],
                r["tail_repeats"],
                r["task_counts"],
            ),
            "rank totals changed",
        )
        all_tasks.update(tasks)
        rows += n
        total += tokens
        tail += repeats
    require(
        not entries
        and (rows, rows, total, tail, all_tasks)
        == (
            c["rows"],
            c["unique_occurrences"],
            c["supervised_tokens"],
            c["tail_repeats"],
            c["task_counts"],
        ),
        "accepted totals or complete occurrence set differ",
    )
    return [
        dict(
            source=src,
            task=task,
            language=lang,
            document_type=kind,
            reads=b[0],
            unpadded_examples=b[0] - b[1],
            padding_reads=b[1],
            supervised_tokens=b[2],
        )
        for (src, task, lang, kind), b in sorted(buckets.items())
    ]


def measure(args):
    ac = pinned(args.accepted, args.accepted_sha)
    name = ac["arm"]
    world, c, ck = ac["world_size"], ac["consumption"], Path(ac["checkpoint"])
    term, integrity = ac["terminal_record"], ac["checkpoint_integrity"]
    w = term["status"]["taskStatuses"]["worker"]
    require(
        name in ARMS
        and ac["status"] == "training_accepted"
        and ac["diagnostic_fixture"] is None
        and world in (8, 16)
        and term["run_dir"] == ac["run_dir"]
        and term["client_exit"] == 0
        and term["status"]["phase"] == "Succeeded"
        and w.get("succeeded") == world // 8
        and not any(
            w.get(k) for k in ("active", "failed", "starting", "pending", "stopped")
        )
        and ck.name == f"checkpoint-{c['optimizer_steps']}"
        and str(ck.parent.parent) == ac["checkpoint_root"]
        and integrity["status"] == "checkpoint_verified"
        and integrity["checkpoint"] == str(ck)
        and integrity["global_step"] == c["optimizer_steps"],
        "final training acceptance required",
    )
    mp = Path(ac["recipe_manifest"])
    manifest = pinned(mp, ac["recipe_manifest_sha256"])
    mix = pinned(args.mix, args.mix_sha)
    recipe = manifest["arms"][name]
    require(
        manifest["status"] == "frozen"
        and mix["plan_sha256"] == manifest["database_sha256"] == ac["plan_sha256"]
        and manifest["common_synthetic_pages"] == mix["unique_training_pages"]
        and c["rows"] == recipe["training_rows"] == c["optimizer_steps"] * 256
        and c["optimizer_steps"] == recipe["optimizer_steps"]
        and ac["recipe_manifest_sha256"]
        == mix["remix_sha256" if name == ARMS[0] else "recipe_sha256"],
        "acceptance, page inventory and training plan refer to different populations",
    )
    src = mp.parent / "PLAN.sqlite"
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        plan = src
        if shutil.disk_usage(temp).free >= src.stat().st_size + (256 << 20):
            plan = Path(shutil.copyfile(src, Path(temp) / "PLAN.sqlite"))
        require(digest(plan) == ac["plan_sha256"], "frozen training plan changed")
        with sqlite3.connect(
            plan.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
        ) as db:
            pages = source_labels(db, mix, args.index)
            entries = occurrences(db, name, pages, recipe)
    buckets = consume(entries, ck.parent / "consumption", c, world)
    return dict(
        arm=name,
        checkpoint=str(ck),
        steps=c["optimizer_steps"],
        total_reads=c["rows"],
        all_supervised_tokens=c["supervised_tokens"],
        distinct_synthetic_full_pages=len(pages),
        common_page_language_count=len(mix["languages"]),
        common_document_type_count=len(mix["document_types"]),
        accepted_sha256=args.accepted_sha,
        mix_sha256=args.mix_sha,
        plan_sha256=ac["plan_sha256"],
        script_sha256=digest(Path(__file__)),
        cells=buckets,
        scope="All accepted training reads; language/type from generator page provenance. "
        "Unpadded crop examples are not distinct whole pages. No model scores.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("accepted", "mix", "index", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--accepted-sha", required=True)
    parser.add_argument("--mix-sha", required=True)
    parser.add_argument("--scratch", type=Path, default=Path("/dev/shm"))
    args = parser.parse_args()
    require(os.path.ismount("/mnt/wangbin02-jfs"), "mount JFS on a CPU worker")
    result = measure(args)
    data = (
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    with args.output.open("xb") as out:
        out.write(data)
    print(
        result["arm"],
        result["total_reads"],
        result["distinct_synthetic_full_pages"],
        flush=True,
    )
