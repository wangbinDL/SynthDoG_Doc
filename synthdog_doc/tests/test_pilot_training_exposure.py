import gzip
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pilot_training_exposure import consume, occurrences, source_labels  # noqa: E402


def records(tmp, tamper=None):
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE common_pages(record_id TEXT);
        CREATE TABLE records(id INTEGER,source_id INTEGER,row INTEGER,family TEXT,element TEXT,
                             record_id TEXT,parent_page TEXT);
        CREATE TABLE plan(rid INTEGER,arm INTEGER,repeat INTEGER);
    """)
    ids = ["sdd:src:p1", "sdd:src:p2"]
    db.executemany("INSERT INTO common_pages VALUES (?)", [(i,) for i in ids])
    db.executemany(
        "INSERT INTO records VALUES (?,?,?,?,?,?,?)",
        [
            (0, 0, 0, "synthetic", "markdown", ids[0], ids[0]),
            (1, 0, 1, "synthetic", "markdown", ids[1], ids[1]),
            (2, 1, 2, "elements", "text", "crop:1", ids[1]),
            (3, 1, 3, "elements", "text", "crop:2", ids[1]),
        ],
    )
    db.executemany(
        "INSERT INTO plan VALUES (?,2,?)", [(0, 0), (1, 0), (2, 0), (3, 0), (1, 1)]
    )
    raw = "".join(
        json.dumps(
            dict(
                record_id=x,
                lang=lang,
                doc_type="book",
                source_kind="src",
                name=x.split(":")[-1],
            )
        )
        + "\n"
        for x, lang in zip(ids, ["bn", "de"])
    ).encode()
    (tmp / "p.jsonl").write_bytes(raw)
    mix = dict(
        unique_training_pages=2,
        index_sha256={"p.jsonl": hashlib.sha256(raw).hexdigest()},
        pages={"bn": {"book": 1}, "de": {"book": 1}},
    )
    if tamper == "source":
        (tmp / "p.jsonl").write_bytes(raw.replace(b'"bn"', b'"de"'))
    labels = source_labels(db, mix, tmp)
    e = occurrences(
        db,
        "C_synth_elements",
        labels,
        dict(
            task_counts={"markdown": 2, "text": 2},
            unique_rows=4,
            training_rows=5,
            tail_repeats=1,
        ),
    )
    db.close()
    parts = [
        [("2:0:1:1", "markdown", True, 11), ("2:1:2:0", "text", False, 3)],
        [
            ("2:0:0:0", "markdown", False, 9),
            ("2:0:1:0", "markdown", False, 11),
            ("2:1:3:0", "text", False, 5),
        ],
    ]
    ranks = []
    for rank, rows in enumerate(parts):
        actual = [
            dict(id=k, task=t, repeat=r, supervised_tokens=n) for k, t, r, n in rows
        ]
        if tamper == "duplicate" and rank == 1:
            actual[-1]["id"] = parts[0][-1][0]
        data = gzip.compress("".join(json.dumps(v) + "\n" for v in actual).encode())
        p = tmp / f"consumed.rank{rank}.jsonl.gz"
        p.write_bytes(data)
        h = hashlib.sha256(data).hexdigest()
        if tamper == "rank" and rank == 1:
            p.write_bytes(gzip.compress(b"{}\n"))
        ranks.append(
            dict(
                rank=rank,
                rows=len(rows),
                unique_occurrences=len(rows),
                supervised_tokens=sum(x[3] for x in rows),
                tail_repeats=sum(x[2] for x in rows),
                task_counts={
                    t: sum(v[1] == t for v in rows) for t in {"markdown", "text"}
                },
                sha256=h,
            )
        )
    return consume(
        e,
        tmp,
        dict(
            status="consumption_verified",
            world_size=2,
            ranks=ranks,
            rows=5,
            unique_occurrences=5,
            supervised_tokens=39,
            tail_repeats=1,
            task_counts={"markdown": 3, "text": 2},
        ),
        2,
    )


def test_crops_share_their_parent_language_and_padding_is_not_an_extra_page(tmp_path):
    sums = {
        (v["language"], v["task"]): (
            v["reads"],
            v["unpadded_examples"],
            v["supervised_tokens"],
        )
        for v in records(tmp_path)
    }
    assert sums == {
        ("bn", "markdown"): (1, 1, 9),
        ("de", "markdown"): (2, 1, 22),
        ("de", "text"): (2, 2, 8),
    }


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("duplicate", "duplicate actual"),
        ("source", "index changed"),
        ("rank", "trace changed"),
    ],
)
def test_changed_provenance_or_equal_counts_with_wrong_inputs_fail(
    tmp_path, fault, reason
):
    with pytest.raises(ValueError, match=reason):
        records(tmp_path, fault)
