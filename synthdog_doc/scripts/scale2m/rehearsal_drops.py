"""Content-keyed drops of the rehearsal waves w01 / w02 for the v2 dataset. v1's drop list of these waves was made by
page name (photo_text_pages.py, spam_backfill.py); the v2 re-render repaginated some of their chunks, so the same
rules are applied again to the pages as they are now, by content:
  photo_with_text     the page prints a pack / story whose photo row holds a photo the text filter rejects
  spam_book_document  the page prints a spam book document (seed_prose.spam_doc)
Run on the v1 roots first (must reproduce v1's lists), then on the v2 roots; writes <out>/drops_w01w02_<label>.jsonl
and prints the differences between the v2 result and the name-keyed list.
  SDD_ASSET_DIR=<assets_2m_full> python3 rehearsal_drops.py --out <dir> [--name-list <drops_v1_in_v2.jsonl>]
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))
from seed_prose import spam_doc  # noqa: E402
from synthdog_doc import corpus as C  # noqa: E402

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")
LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it".split(",")
KINDS = {"news": "news_photos", "feature": "feature_photos", "lesson": "lesson_photos", "ppt": "ppt_photos"}


def bad_items(w):
    """lang -> pack pids / ('story', idx) whose photo row holds a rejected photo; lang -> spam prose pack pids."""
    cont = J / "content_2m" / w
    bad, spam = collections.defaultdict(set), collections.defaultdict(set)
    for lang in LANGS:
        for kind, side in KINDS.items():
            f = cont / lang / f"{kind}.jsonl"
            src = [json.loads(x) for x in open(f, encoding="utf-8")] if f.exists() else []
            pids = {r.get("_idx"): r.get("_pid") for r in src}
            g = cont / lang / f"{side}.jsonl"
            rows = {}
            for x in (open(g, encoding="utf-8") if g.exists() else []):
                try:
                    d = json.loads(x)
                except ValueError:
                    continue
                if not d.get("_pid") or d.get("_pid") == pids.get(d.get("_idx")):
                    rows[d.get("_idx")] = d
            for i, d in rows.items():
                if any(os.path.exists(p.get("path", "")) and not C._text_ok(p.get("path"), lang)
                       for p in d.get("photos") or []):
                    bad[lang].add(("story", i) if kind == "news" else pids.get(i))
    plan = [json.loads(x) for x in open(cont / "_plan.jsonl", encoding="utf-8")]
    for lang in LANGS:
        f = cont / lang / "prose.jsonl"
        flagged = set()
        for x in (open(f, encoding="utf-8") if f.exists() else []):
            d = json.loads(x)
            if spam_doc(" ".join(p for s in d.get("sections") or [] for p in s.get("paras") or [])):
                flagged.add(d.get("_idx"))
        for c in plan:
            if c["lang"] == lang:
                for u in c.get("units") or []:
                    if u.get("pack_kind") == "prose" and u.get("pack_idx") in flagged:
                        spam[lang].add(u.get("pack_pid"))
    return bad, spam


def scan(w, root, bad, spam):
    out = {}
    for f in sorted((root / "shards").glob("*.parquet")):
        for r in pq.read_table(str(f), columns=["name", "lang", "meta"]).to_pylist():
            st = json.loads(r["meta"]).get("stream") or {}
            lg = r["lang"]
            why = []
            if (st.get("pack") and st["pack"] in bad.get(lg, set())) or any(("story", s) in bad.get(lg, set())
                                                                         for s in st.get("stories") or []):
                why.append("photo_with_text")
            if st.get("pack") and st["pack"] in spam.get(lg, set()):
                why.append("spam_book_document")
            if why:
                out[(w, r["name"])] = why
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--name-list", default="/data/synthdog-doc/scale-2m-v2/results/drops_v1_in_v2.jsonl")
    ap.add_argument("--v1-list", default="/data/synthdog-doc/scale-2m/dataset/drop_pages.jsonl")
    a = ap.parse_args()
    res = {}
    for label, base in (("v1", J / "scale2m_rehearsal"), ("v2", J / "scale2m_v2")):
        drops = {}
        for w in ("w01", "w02"):
            bad, spam = bad_items(w)
            drops.update(scan(w, base / w, bad, spam))
        res[label] = drops
        with open(Path(a.out) / f"drops_w01w02_{label}.jsonl", "w", encoding="utf-8") as fh:
            for (w, n), why in sorted(drops.items()):
                fh.write(json.dumps({"wave": w, "name": n, "reasons": why}, ensure_ascii=False) + "\n")
        print(f"{label}: {len(drops)} pages {collections.Counter(r for v in drops.values() for r in v)}", flush=True)
    v1_list = {(d["wave"], d["name"]) for d in map(json.loads, open(a.v1_list, encoding="utf-8"))}
    named = {(d["wave"], d["name"]) for d in map(json.loads, open(a.name_list, encoding="utf-8"))}
    print(f"self-check on the v1 roots: recomputed {len(res['v1'])}, v1 list {len(v1_list)}, "
          f"only recomputed {len(set(res['v1']) - v1_list)}, only v1 list {len(v1_list - set(res['v1']))}", flush=True)
    v2 = set(res["v2"])
    print(f"v2 roots: content-keyed {len(v2)}, name-keyed list {len(named)}, both {len(v2 & named)}, "
          f"to add (content says drop, name list kept) {len(v2 - named)}, to restore (name list dropped, content clean) "
          f"{len(named - v2)}", flush=True)
    print("examples to add", sorted(v2 - named)[:5], "to restore", sorted(named - v2)[:5], flush=True)
    print("REHEARSAL_DROPS_DONE", flush=True)


if __name__ == "__main__":
    main()
