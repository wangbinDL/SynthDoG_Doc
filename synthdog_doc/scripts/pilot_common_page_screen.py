"""Explain why pages from the synthetic pool did or did not enter all three pilot recipes."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from pilot_page_mix import digest, pinned

LIMIT = 8192
LENGTH = "answer_exceeds_8192"
PAIR_SQL = """
SELECT m.record_id, m.image_sha, l.image_sha, m.status, m.target_tokens,
       mc.id IS NOT NULL, l.status, l.target_tokens, lc.id IS NOT NULL,
       cp.record_id IS NOT NULL
FROM records m
LEFT JOIN records l ON l.family='elements' AND l.element='layout' AND l.parent_page=m.record_id
LEFT JOIN candidates mc ON mc.id=m.id
LEFT JOIN candidates lc ON lc.id=l.id
LEFT JOIN common_pages cp ON cp.record_id=m.record_id
WHERE m.family='synthetic' AND m.element='markdown'
"""


def need(value, reason):
    if not value:
        raise ValueError(reason)


def target_state(status, tokens, candidate):
    need(isinstance(status, str) and bool(status), "missing source task")
    need(candidate in (0, 1) and (not candidate or status == "ok"), "candidate did not pass the source audit")
    if status in ("ok", LENGTH):
        need(type(tokens) is int and tokens > 0 and ((tokens > LIMIT) == (status == LENGTH)),
             "stored target length and audit reason disagree")
    return ("ready" if candidate else "ok_not_candidate") if status == "ok" else status


def explain(db, audited_counts, mix):
    kept, excluded, seen = set(), set(), set()
    by_cell = [Counter(), Counter()]
    source = Counter()
    pairs = Counter()
    for page, mi, li, ms, mt, mc, ls, lt, lc, common in db.execute(PAIR_SQL):
        need(page not in seen and isinstance(mi, str) and len(mi) == 64 and mi == li,
             "missing, duplicated, or image-mismatched Markdown/layout pair")
        seen.add(page)
        prefix, kind, name = page.split(":", 2)
        typ, lang, *_ = name.split("__")
        need(prefix == "sdd" and kind and lang in mix["languages"] and typ in mix["document_types"],
             "page outside verified generator labels")
        source["markdown", ms] += 1
        source["layout", ls] += 1
        m = target_state(ms, mt, mc)
        layout = target_state(ls, lt, lc)
        need(bool(common) == (m == layout == "ready"), "replayed candidates differ from frozen common set")
        if common:
            kept.add(page)
        else:
            excluded.add(page)
            pairs[m, layout] += 1
        by_cell[0 if common else 1][lang, typ] += 1
    # Read actual selected full-page IDs for each arm, independently of the common-pages flag.
    for arm in range(3):
        selected = [r[0] for r in db.execute("""
            SELECT r.record_id FROM records r WHERE r.family='synthetic' AND r.element='markdown'
            AND EXISTS(SELECT 1 FROM selected s WHERE s.arm=? AND s.rid=r.id)""", (arm,))]
        need(len(selected) == len(kept) and set(selected) == kept, "actual recipe pages differ")
    expected = {(task, status): n for family, task, status, n in audited_counts
                if (family, task) in (("synthetic", "markdown"), ("elements", "layout"))}
    need(dict(source) == expected, "source audit totals differ")
    need(len(seen) == mix["source_pages"] and len(kept) == mix["unique_training_pages"] and
         len(kept) + sum(pairs.values()) == len(seen), "excluded IDs do not reconcile")
    for index, key in enumerate(("pages", "excluded")):
        wanted = {(lang, typ): n for lang, types in mix[key].items() for typ, n in types.items() if n}
        need(dict(by_cell[index]) == wanted, "different population by language or document type")
    return {"eligible_after_first_screen": len(seen), "common_pages_each_arm": len(kept),
            "not_in_common": len(excluded), "output_token_limit": LIMIT,
            "excluded_pairs": [{"markdown": a, "layout": b, "pages": n} for (a, b), n in sorted(pairs.items())],
            "excluded_by_document_type": {t: sum(n for (_, y), n in by_cell[1].items() if y == t)
                                          for t in sorted({t for _, t in by_cell[1]})},
            "excluded_ids_sha256": hashlib.sha256(("\n".join(sorted(excluded))+"\n").encode()).hexdigest(),
            "scope": "Final unpadded common recipe, after initial synthetic screening. Reasons are per page and task. "
                     "A ready target passed both source and later candidate selection; no claim about recognition quality."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ["recipe", "remix", "mix"]:
        p.add_argument("--"+n, required=True, type=Path)
        p.add_argument("--"+n+"-sha", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--scratch", default=Path("/dev/shm"), type=Path)
    a = p.parse_args()
    recipe, remix, mix = (pinned(getattr(a, n), getattr(a, n+"_sha")) for n in ("recipe", "remix", "mix"))
    plan = a.recipe.parent/"PLAN.sqlite"
    need(recipe["status"] == remix["status"] == "frozen" and
         recipe["database_sha256"] == remix["database_sha256"] == mix["plan_sha256"] and
         a.recipe_sha == mix["recipe_sha256"] and a.remix_sha == mix["remix_sha256"] and
         recipe["source_status_counts"] == remix["source_status_counts"] and
         recipe["common_synthetic_pages"] == remix["common_synthetic_pages"] == mix["unique_training_pages"],
         "different trained plans or source audits")
    with tempfile.TemporaryDirectory(dir=a.scratch) as folder:
        if shutil.disk_usage(folder).free > plan.stat().st_size + (512 << 20):
            plan = Path(shutil.copyfile(plan, Path(folder)/plan.name))
        need(digest(plan) == mix["plan_sha256"], "unexpected database")
        db = sqlite3.connect(plan.resolve().as_uri()+"?mode=ro&immutable=1", uri=True)
        try:
            result = explain(db, recipe["source_status_counts"], mix)
        finally:
            db.close()
    result["inputs"] = {"recipe": a.recipe_sha, "remix": a.remix_sha, "mix": a.mix_sha,
                        "plan": mix["plan_sha256"], "program": digest(Path(__file__)),
                        "page_mix_program": digest(Path(__file__).with_name("pilot_page_mix.py"))}
    # Expose only a complete, new aggregate. Never replace a prior report.
    with tempfile.NamedTemporaryFile(dir=a.output.parent, delete=False) as stream:
        tmp = Path(stream.name)
        stream.write((json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode())
        os.fchmod(stream.fileno(), 0o644)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(tmp, a.output)
    finally:
        tmp.unlink()


if __name__ == "__main__":
    main()
