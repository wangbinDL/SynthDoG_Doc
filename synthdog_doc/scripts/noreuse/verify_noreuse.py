"""Acceptance check of a no-reuse render (generate.py --plan ... --format parquet).

  1. completeness : pages per chunk vs the plan's page budget; render errors (from _gen_log_p*.jsonl)
  2. ledger       : every page meta names its document unit / pack (stream.pack) and news stories (stream.stories);
                    a pack must appear in one document unit only, a story on one page only, and only packs / stories
                    the plan gave to that chunk
  3. reuse        : the same paragraph fingerprint scan as reuse_scan.py (body blocks >= 40 characters, digits folded)
                    over all pages; plus short body blocks (12-39 characters) reported separately
  4. documents    : pages per document, first / middle / last page mix, pages that end a document early

  python3 verify_noreuse.py --root /mnt/.../noreuse_pilot/v1 --plan plan_v1.jsonl --out verify.json --procs 40
"""
import argparse
import collections
import glob
import hashlib
import json
import re
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

BODY_SKIP = {"header", "footer", "page_number", "abandon", "figure", "table", "equation_isolated", "equation_caption"}
_WS = re.compile(r"\s+")
_DIG = re.compile(r"[0-9٠-٩۰-۹०-९০-৯๐-๙]")


def norm(text):
    return _DIG.sub("0", _WS.sub(" ", unicodedata.normalize("NFKC", text)).strip().lower())


def fp(t):
    return hashlib.blake2b(t.encode("utf-8"), digest_size=8).hexdigest()


def scan(path):
    out = []
    for r in pq.read_table(path, columns=["name", "doc_type", "lang", "odb", "meta"]).to_pylist():
        odb, meta = json.loads(r["odb"]), json.loads(r["meta"])
        longs, shorts = [], []
        for b in odb["layout_dets"]:
            if b["category_type"] in BODY_SKIP:
                continue
            t = norm(b.get("text") or "")
            if len(t) >= 40:
                longs.append(fp(t))
            elif len(t) >= 12:
                shorts.append(fp(t))
        out.append({"name": r["name"], "type": r["doc_type"], "lang": r["lang"], "shard": Path(path).stem,
                    "long": longs, "short": shorts, "stream": meta.get("stream") or {}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    plan = {c["tag"]: c for c in (json.loads(x) for x in open(a.plan, encoding="utf-8") if x.strip())}
    files = sorted(glob.glob(f"{a.root}/shards/*.parquet"))
    pages = []
    with ProcessPoolExecutor(a.procs) as ex:
        for res in ex.map(scan, files, chunksize=4):
            pages += res
    rep = {"shards": len(files), "plan_chunks": len(plan), "pages": len(pages)}
    # 1. completeness
    by_chunk = collections.Counter(p["shard"] for p in pages)
    rep["missing_chunks"] = sorted(set(plan) - set(by_chunk))
    short = {t: (by_chunk[t], c["pages"]) for t, c in plan.items() if t in by_chunk and by_chunk[t] < c["pages"]}
    rep["chunks_short_of_budget"] = len(short)
    rep["pages_short_of_budget"] = sum(b - n for n, b in short.values())
    rep["short_by_type"] = dict(collections.Counter(plan[t]["doc_type"] for t in short))
    errs, ends = collections.Counter(), collections.Counter()
    last = {}
    # one record per page name; a re-render log (_gen_log_fix*.jsonl) overrides the first pass
    for f in sorted(glob.glob(f"{a.root}/_gen_log_*.jsonl"), key=lambda f: ("_fix" in f, f)):
        for x in open(f, encoding="utf-8"):
            d = json.loads(x)
            if not d.get("skipped"):
                last[d["name"]] = d
    for d in last.values():
        if d.get("error"):
            errs[d["error"].split(":")[0]] += 1
        elif d.get("doc_end"):              # document stopped at items no page can hold (stream.py), not an error
            ends[d["name"].split("__")[0]] += 1
    rep["render_errors"] = dict(errs)
    rep["documents_ended_at_unplaceable_item"] = dict(ends)
    # 2. ledger
    pack_units = collections.defaultdict(set)
    story_pages = collections.defaultdict(set)
    foreign_pack = foreign_story = no_pack = 0
    for p in pages:
        st, c = p["stream"], plan.get(p["shard"]) or {}
        if st.get("pack"):
            pack_units[(p["lang"], st["pack"])].add((p["shard"], st.get("doc")))
            if st["pack"] not in {u.get("pack_pid") for u in c.get("units") or []}:
                foreign_pack += 1
        elif p["type"] not in ("newspaper",) and not str(st.get("doc", "")).startswith(("br", "co", "ad")):
            no_pack += 1
        allowed = set(c.get("stories") or [])
        for s in st.get("stories") or []:
            story_pages[(p["lang"], s)].add(p["name"])
            if s not in allowed:
                foreign_story += 1
    rep["ledger"] = {"packs_printed": len(pack_units),
                     "packs_in_two_documents": sum(1 for v in pack_units.values() if len(v) > 1),
                     "stories_printed": len(story_pages),
                     "stories_on_two_pages": sum(1 for v in story_pages.values() if len(v) > 1),
                     "pages_with_pack_not_planned_for_chunk": foreign_pack,
                     "story_not_planned_for_chunk": foreign_story,
                     "doc_pages_without_pack_id": no_pack}
    # 3. reuse
    where = collections.defaultdict(set)
    where_s = collections.defaultdict(set)
    for i, p in enumerate(pages):
        for h in set(p["long"]):
            where[(p["lang"], h)].add(i)
        for h in set(p["short"]):
            where_s[(p["lang"], h)].add(i)
    cells = collections.defaultdict(lambda: collections.Counter())
    for i, p in enumerate(pages):
        c = cells[p["type"]]
        u = set(p["long"])
        c["pages"] += 1
        c["paras"] += len(u)
        d = sum(1 for h in u if len(where[(p["lang"], h)]) > 1)
        c["dup_paras"] += d
        c["pages_mostly_dup"] += bool(u) and d >= 0.5 * len(u)
        us = set(p["short"])
        c["shorts"] += len(us)
        c["dup_shorts"] += sum(1 for h in us if len(where_s[(p["lang"], h)]) > 1)
    rep["reuse"] = {t: dict(c, dup_para_share=round(c["dup_paras"] / max(1, c["paras"]), 4),
                            mostly_dup_page_share=round(c["pages_mostly_dup"] / max(1, c["pages"]), 4),
                            dup_short_share=round(c["dup_shorts"] / max(1, c["shorts"]), 4))
                    for t, c in sorted(cells.items())}
    tot = collections.Counter()
    for c in cells.values():
        tot.update(c)
    rep["reuse_total"] = dict(tot, dup_para_share=round(tot["dup_paras"] / max(1, tot["paras"]), 4))
    top = sorted(((len(v), k) for k, v in where.items() if len(v) > 1), reverse=True)[:20]
    rep["most_repeated_paragraphs"] = [{"lang": k[0], "pages": n, "examples": sorted(pages[i]["name"] for i in
                                        where[k])[:3]} for n, k in top]
    # 4. documents
    docs = collections.defaultdict(list)
    for p in pages:
        st = p["stream"]
        if "page" in st:
            docs[(p["shard"], st.get("doc"))].append(st)
    lens = collections.defaultdict(list)
    for (shard, _), sts in docs.items():
        lens[plan.get(shard, {}).get("doc_type", "?")].append(len(sts))
    rep["pages_per_document"] = {t: {"docs": len(v), "mean": round(sum(v) / len(v), 2), "max": max(v),
                                     "single_page_share": round(sum(1 for x in v if x == 1) / len(v), 3)}
                                 for t, v in sorted(lens.items())}
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("shards", "plan_chunks", "pages", "missing_chunks", "pages_short_of_budget",
                                          "render_errors", "documents_ended_at_unplaceable_item", "ledger",
                                          "reuse_total")}, ensure_ascii=False))
    print("VERIFY_DONE", flush=True)


if __name__ == "__main__":
    main()
