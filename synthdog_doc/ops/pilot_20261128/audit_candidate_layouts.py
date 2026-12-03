"""Inventory original candidates omitted before layout derivation; retain aggregates only."""

import collections
import concurrent.futures as futures
import datetime as dt
import hashlib
import io
import json
import multiprocessing as mp
import os
import socket
import sqlite3
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
CODE = HERE / "frozen"
sys.path.insert(0, str(CODE))
import prepare_pilot_elements  # noqa: E402 -- use the deployed, hash-checked builders
import prepare_pilot_synthetic  # noqa: E402 -- use the deployed, hash-checked builders
from prepare_pilot_elements import derive  # noqa: E402 -- use the deployed, hash-checked builders
from prepare_pilot_synthetic import clean_target  # noqa: E402 -- use the deployed, hash-checked builders

JFS = Path("/mnt/wangbin02-jfs")
DATA = JFS / "processed/synthdog_doc/pilot-20261128-v1"
JREPORT = (
    DATA
    / "reports/common-training-page-mix-20261203-v1/raw-candidate-layout-20261204-v2.json"
)
PRIOR = "6accd9f42f370ad14f831d7ddf6d139224aceccdb9e257e2d347746602ad17ad"
SPEC = "9d6375debac80608f6daa03bde53208a3e258e94bd27a31db94ece831cc233d8"
FP = "a9d7a9b2ab2fb286be9bb61f97725bf0f017067c13a62c29a3d6968374d8e9d0"
INCLUDED = set()
NAMES = set()
KNOWN = set()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pinned(p, expected):
    raw = p.read_bytes()
    need(sha(raw) == expected, "changed input: " + p.name)
    return json.loads(raw)


def init(included, names, known):
    global INCLUDED, NAMES, KNOWN
    INCLUDED, NAMES, KNOWN = included, names, known
    pa.set_cpu_count(1)


def excluded(row, rid):
    name = row["name"]
    if name in KNOWN:
        reason = "known_real_overlap"
    elif name in NAMES:
        reason = "eval_name_overlap"
    else:
        need(
            not clean_target(row["markdown"]),
            "unexpected exclusion outside the original filter",
        )
        reason = "empty_target"
    counts = collections.Counter(pages=1)
    with Image.open(io.BytesIO(row["image"])) as im:
        need(im.size == (row["width"], row["height"]), "source image dimensions differ")
        im.load()
    counts["decoded_images"] = 1
    ann = row["odb"]
    if isinstance(ann, str):
        ann = json.loads(ann)
    if ann is not None and isinstance(ann.get("layout_dets"), list):
        counts["has_layout_list"] = 1
        counts["nonempty_layout_list"] = int(bool(ann["layout_dets"]))
        info = ann["page_info"]
        if Path(info["image_path"]).stem == name and (
            info["width"],
            info["height"],
        ) == (row["width"], row["height"]):
            counts["annotation_matches_image_name_and_dimensions"] = 1
            stats = collections.Counter()
            task_counts = collections.Counter()
            for sample, _ in derive(
                row, {"record_id": rid, "source": row["source"]}, stats
            ):
                task = sample["element"]
                need(
                    task in ("text", "formula", "layout", "table"),
                    "unexpected target task",
                )
                task_counts[task] += 1
            need(task_counts["layout"] <= 1, "duplicate full-page layout")
            counts["has_usable_layout_target"] = task_counts["layout"]
            if not task_counts["layout"]:
                counts["no_layout_with_no_visible_blocks_or_invalid"] = 1
                for key, val in stats.items():
                    if key.startswith("bad_geometry_or_type:"):
                        counts["no_layout_pages_with_" + key] = int(val > 0)
            counts["with_any_recognition_crop"] = int(
                any(task_counts[t] for t in ("text", "formula", "table"))
            )
            for task in ("text", "formula", "table"):
                counts["with_" + task + "_crop"] = int(task_counts[task] > 0)
                counts["derived_" + task + "_crops"] = task_counts[task]
    # Retain a content fingerprint, never an answer, image or example from the exclusions.
    identity = sha(
        json.dumps(
            [
                rid,
                reason,
                sha(row["image"]),
                sha(json.dumps(ann, sort_keys=True, ensure_ascii=False).encode()),
                sorted(counts.items()),
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    )
    return reason, dict(counts), identity


def scan(source):
    kind, src = source
    p = Path(src)
    rows = []
    records = []
    if kind == "v6":
        name = p.stem
        rid = f"sdd:{kind}:{name}"
        records.append(rid)
        if rid not in INCLUDED:
            meta = json.loads(p.with_suffix(".meta.json").read_bytes())
            odb = p.with_suffix(".json")
            rows.append(
                {
                    "name": name,
                    "image": p.read_bytes(),
                    "width": meta["size"][0],
                    "height": meta["size"][1],
                    "markdown": p.with_suffix(".md").read_text(),
                    "odb": json.loads(odb.read_bytes()) if odb.exists() else None,
                }
            )
    else:
        need(kind == "prod200k", "unknown raw source")
        parquet = pq.ParquetFile(p)
        for n in range(parquet.num_row_groups):
            names = (
                parquet.read_row_group(n, columns=["name"], use_threads=False)
                .column(0)
                .to_pylist()
            )
            ids = [f"sdd:{kind}:{key}" for key in names]
            records.extend(ids)
            missed = [i for i, rid in enumerate(ids) if rid not in INCLUDED]
            if missed:
                block = parquet.read_row_group(
                    n,
                    columns=["name", "image", "width", "height", "markdown", "odb"],
                    use_threads=False,
                )
                selected = block.take(missed).to_pylist()
                need(
                    [line["name"] for line in selected] == [names[i] for i in missed],
                    "row selection mismatch",
                )
                rows.extend(selected)
    return records, [
        (
            f"sdd:{kind}:" + row["name"],
            *excluded(dict(row, source=src), f"sdd:{kind}:" + row["name"]),
        )
        for row in rows
    ]


def main():
    need(os.path.ismount(JFS), "JFS is not mounted")
    prior = pinned(SRC / "page_layout_coverage_20261204_v1/result.json", PRIOR)
    man = pinned(
        DATA / "synthetic/MANIFEST.json", prior["pins"]["synthetic/MANIFEST.json"]
    )
    spec = pinned(DATA / "synthetic/BUILD_SPEC.json", SPEC)
    element_manifest = pinned(
        DATA / "elements/MANIFEST.json", prior["pins"]["elements/MANIFEST.json"]
    )
    actual_element = Path(prepare_pilot_elements.__file__).resolve()
    actual_synthetic = Path(prepare_pilot_synthetic.__file__).resolve()
    need(
        actual_element == CODE / "prepare_pilot_elements.py"
        and actual_synthetic == CODE / "prepare_pilot_synthetic.py",
        "wrong imported source",
    )
    need(
        file_sha(actual_element) == element_manifest["spec"]["code_sha256"]
        and file_sha(actual_synthetic) == spec["code_sha256"]
        and prepare_pilot_elements.VERSION
        == element_manifest["spec"]["version"]
        == "sdd-elements-v2",
        "not the training data builder",
    )
    fp = pinned(SRC / "eval_fingerprints.json", FP)
    need(
        not spec["canary"]
        and man["spec_sha256"] == SPEC
        and man["fingerprints_sha256"] == FP,
        "wrong build",
    )
    plan = DATA / "recipes_v1/PLAN.sqlite"
    need(file_sha(plan) == prior["training_plan_sha256"], "plan content differs")
    with sqlite3.connect(plan.as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        kept = db.execute(
            "SELECT record_id FROM records WHERE family='synthetic' AND element='markdown'"
        ).fetchall()
    keep = frozenset(rid for (rid,) in kept)
    need(
        len(kept)
        == len(keep)
        == prior["pages_with_both_image_matched_markdown_and_layout"],
        "non-unique input pages",
    )
    sources = spec["sources"]
    need(
        len(sources) == man["input_sources"] == len(set(tuple(s) for s in sources)),
        "source list duplicate or incomplete",
    )
    sample = []
    for g in ("g1", "g2", "g3", "g4"):
        sample += next(
            ([s] for s in sources if s[0] == "prod200k" and g in Path(s[1]).parts), []
        )
    sample.extend(
        [
            s
            for s in sources
            if s[0] == "v6" and ("sdd:v6:" + Path(s[1]).stem) not in keep
        ][:12]
    )
    need(len(sample) > 4, "no raw v6 canary exclusions")
    init(keep, frozenset(fp["names"]), frozenset(fp["known_overlap"]))
    trial = [scan(s) for s in sample]
    trial_n = sum(len(x[1]) for x in trial)
    need(trial_n > 0, "no excluded canary rows")
    print("canary OK", len(sample), trial_n, flush=True)
    seen = set()
    evidence = {}
    groups = collections.defaultdict(collections.Counter)
    with futures.ProcessPoolExecutor(
        max_workers=8,
        mp_context=mp.get_context("spawn"),
        initializer=init,
        initargs=(keep, NAMES, KNOWN),
    ) as pool:
        for i, (records, misses) in enumerate(pool.map(scan, sources, chunksize=12)):
            need(
                not seen.intersection(records) and len(records) == len(set(records)),
                "ambiguous source page ID",
            )
            seen.update(records)
            for rid, reason, counts, fingerprint in misses:
                need(
                    rid not in evidence and rid not in keep,
                    "ineligible and eligible pages overlap",
                )
                evidence[rid] = fingerprint
                groups[reason].update(counts)
            if (i + 1) % 1500 == 0:
                print(
                    "checked sources",
                    i + 1,
                    "pages",
                    len(seen),
                    "early-excluded",
                    len(evidence),
                    flush=True,
                )
    need(
        keep <= seen
        and seen - keep == evidence.keys()
        and len(seen) == man["counts"]["input"],
        "population key difference",
    )
    expected = {
        k: v for k, v in man["counts"].items() if k not in ("input", "accepted")
    }
    need(
        {k: v["pages"] for k, v in groups.items()} == expected,
        "exclusion counts differ from frozen manifest",
    )
    out = {
        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "worker": socket.gethostname(),
        "raw_input_pages": len(seen),
        "raw_input_sources": len(sources),
        "early_excluded_pages": len(evidence),
        "eligible_with_verified_layout": len(keep),
        "early_excluded_by_reason": dict(groups),
        "excluded_binding_sha256": sha(json.dumps(sorted(evidence.items())).encode()),
        "input_sha256": {
            "prior": PRIOR,
            "sources": SPEC,
            "fingerprints": FP,
            "plan": prior["training_plan_sha256"],
            "element_derivation": file_sha(actual_element),
            "whole_page_builder": file_sha(actual_synthetic),
            "audit": file_sha(Path(__file__)),
        },
        "element_builder_version": prepare_pilot_elements.VERSION,
        "canary_sources": len(sample),
        "canary_excluded": trial_n,
        "scope": "Previously excluded pages only: source image decoded, original annotation linked by ID and dimensions, frozen layout/crop derivation replayed in memory. Previously included pages use the separately verified image-matched layout census. No human accuracy judgment, training change, new evaluation or retained crop.",
    }
    raw = (
        json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()
    for dest in [JREPORT, HERE / "result.json"]:
        with dest.open("xb") as f:
            f.write(raw)
    print("raw inventory done", len(seen), len(evidence), sha(raw), flush=True)


if __name__ == "__main__":
    main()
