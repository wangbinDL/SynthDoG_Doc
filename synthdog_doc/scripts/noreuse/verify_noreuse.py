"""Acceptance check of a no-reuse render (generate.py --plan ... --format parquet).

  1. completeness : pages per chunk vs the plan's page budget; render errors (from _gen_log_p*.jsonl)
  2. ledger       : every page meta names its document unit / pack (stream.pack) and news stories (stream.stories);
                    a pack must appear in one document unit only, a story on one page only, and only packs / stories
                    the plan gave to that chunk
  3. reuse        : the same paragraph fingerprint scan as reuse_scan.py (body blocks >= 40 characters, digits folded)
                    over all pages; plus short body blocks (12-39 characters) reported separately
  4. documents    : pages per document, first / middle / last page mix, pages that end a document early

  python3 verify_noreuse.py --root /mnt/.../noreuse_pilot/v1 --plan plan_v1.jsonl --out verify.json --procs 40
  # several waves of one library at once (ledger and reuse across the waves): comma-separated roots / plans, and the
  # waves' content roots so stories are compared by their news-pool id (story numbers are per wave)
  python3 verify_noreuse.py --root <out>/w01,<out>/w02 --plan <c>/w01/_plan.jsonl,<c>/w02/_plan.jsonl \
      --content <c>/w01,<c>/w02 --out verify.json
"""
import argparse
import collections
import glob
import hashlib
import json
import os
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


EVAL_LONG = 80        # a paragraph of the REAL eval set (v1) printed verbatim at >= 80 characters blocks a wave
_EV = None            # (wave_gate.py); everything else is reported: shorter lines (exam rubrics, headings finalize lets
                      # through on purpose), the synthetic benchmarks bench900 / bench1080 (rendered by this generator:
                      # they share its template text, e.g. a book's copyright notice), and template packs
TEMPLATE_KINDS = ("locale", "locale_x", "imprint", "ads", "ads2", "disclosures")   # = corpus.TEMPLATE_KINDS: shared
TEMPLATE_DIR = "/data/synthdog-doc/content"                                          # by every page of a language


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            if not str(k).startswith("_"):
                yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def template_fps(root=TEMPLATE_DIR):
    """Fingerprints of the template packs' text (every line >= 40 characters after norm)."""
    out = set()
    for f in glob.glob(f"{root}/*/*.jsonl"):
        if Path(f).stem not in TEMPLATE_KINDS:
            continue
        for x in open(f, encoding="utf-8"):
            try:
                row = json.loads(x)
            except ValueError:
                continue
            for s_ in _strings(row):
                for part in s_.split("\n"):
                    t = norm(part)
                    if len(t) >= 40:
                        out.add(fp(t))
    return out


def _eval_fps():
    global _EV
    if _EV is None:
        p = os.environ.get("VERIFY_EVAL_FP")
        _EV = json.loads(open(p, encoding="utf-8").read()) if p else {}
    return _EV


def scan(args):
    wave, path, root_name = args
    ev = _eval_fps()
    out = []
    for r in pq.read_table(path, columns=["name", "doc_type", "lang", "odb", "meta"]).to_pylist():
        odb, meta = json.loads(r["odb"]), json.loads(r["meta"])
        longs, shorts, evh = [], [], []
        for b in odb["layout_dets"]:
            if b["category_type"] in BODY_SKIP:
                continue
            t = norm(b.get("text") or "")
            if len(t) >= 40:
                f = fp(t)
                longs.append(f)
                if f in ev:
                    evh.append({"fp": f, "chars": len(t), "set": ev[f], "cat": b["category_type"], "text": t[:100]})
            elif len(t) >= 12:
                shorts.append(fp(t))
        out.append({"name": r["name"], "type": r["doc_type"], "lang": r["lang"], "shard": wave + Path(path).stem, "root": root_name,
                    "long": longs, "short": shorts, "stream": meta.get("stream") or {}, "eval": evh})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--content", default="", help="content roots of the waves (story ids -> news-pool ids)")
    ap.add_argument("--eval", default="/data/synthdog-doc/bench/bench900,/data/synthdog-doc/bench/bench1080,"
                                      "/data/synthdog-doc/evalset/release/v1",
                    help="eval sets (dirs with omnidocbench_gt.json): printed body paragraphs identical to an eval "
                         "paragraph (after norm) are counted per wave -- a last check behind finalize's near-dup exclusion")
    ap.add_argument("--dups-out", default=None, help="write the packs / stories printed twice, with their pages")
    ap.add_argument("--drops", default=None, help="drop lists (jsonl {wave, name}, comma separated): pages left out")
    ap.add_argument("--printed-out", default=None, help="write {wave: {packs: {lang: [pid]}, stories: {lang: [idx]}}} "
                                                        "of what each wave printed (finalize_library.py --prior-printed)")
    a = ap.parse_args()
    roots, plans = a.root.split(","), a.plan.split(",")
    tag = (lambda i: f"{i}:") if len(roots) > 1 else (lambda i: "")
    ev = {}                                   # eval paragraph fingerprints -> eval set, read by the scan workers
    for ed in (x for x in a.eval.split(",") if x):
        g = Path(ed) / "omnidocbench_gt.json"
        for page in json.loads(g.read_text(encoding="utf-8")) if g.exists() else []:
            for b in page.get("layout_dets") or []:
                t = norm(b.get("text") or "")
                if len(t) >= 40:
                    ev.setdefault(fp(t), Path(ed).name)
    evf = Path(a.out).with_name(Path(a.out).name + ".evalfp.json")
    evf.write_text(json.dumps(ev), encoding="utf-8")
    os.environ["VERIFY_EVAL_FP"] = str(evf)
    plan, files, story_key = {}, [], {}
    for i, (root, pf) in enumerate(zip(roots, plans)):
        for c in (json.loads(x) for x in open(pf, encoding="utf-8") if x.strip()):
            plan[tag(i) + c["tag"]] = c
        files += [(tag(i), f, Path(root).name) for f in sorted(glob.glob(f"{root}/shards/*.parquet"))]
    for i, croot in enumerate(x for x in a.content.split(",") if x):
        for f in glob.glob(f"{croot}/*/news.jsonl"):
            for x in open(f, encoding="utf-8"):
                d = json.loads(x)
                story_key[(tag(i), d["_lang"], d["_idx"])] = d.get("_pool_id") or d.get("url")
    pages = []
    with ProcessPoolExecutor(a.procs) as ex:
        for res in ex.map(scan, files, chunksize=4):
            pages += res
    n_dropped = 0
    if a.drops:                               # verify the dataset as released: pages of the drop lists left out
        dropped = set()
        for f in a.drops.split(","):
            for x in open(f, encoding="utf-8"):
                d = json.loads(x)
                dropped.add((d["wave"], d["name"]))
        keep = [p for p in pages if (p["root"], p["name"]) not in dropped]
        n_dropped = len(pages) - len(keep)
        pages = keep
    rep = {"shards": len(files), "plan_chunks": len(plan), "pages": len(pages), "pages_dropped_by_lists": n_dropped}
    by_lang, by_lt = {}, {}
    for p in pages:                           # pages per wave tag ("0", "1", ... or "_" for one wave) and language
        w = p["shard"].split(":", 1)[0] if ":" in p["shard"] else "_"
        by_lang.setdefault(w, collections.Counter())[p["lang"]] += 1
        by_lt.setdefault(w, collections.Counter())[f"{p['lang']}|{p['type']}"] += 1
    rep["pages_by_lang"] = {w: dict(c) for w, c in by_lang.items()}
    rep["pages_by_lang_type"] = {w: dict(c) for w, c in by_lt.items()}
    evf.unlink()
    tmpl = template_fps()
    cls = {k: collections.Counter() for k in ("real", "bench", "template", "short")}
    examples = {}
    for p in pages:
        w = p["shard"].split(":", 1)[0] if ":" in p["shard"] else "_"
        for h in p["eval"]:
            c = ("short" if h["chars"] < EVAL_LONG else "template" if h["fp"] in tmpl
                 else "real" if h["set"] == "v1" else "bench")
            cls[c][w] += 1
            ex = examples.setdefault(w, {}).setdefault(c, [])
            if len(ex) < 6:
                ex.append(dict({k: v for k, v in h.items() if k != "fp"}, page=p["name"]))
    rep["eval_paragraphs"] = len(ev)
    rep["eval_template_fps"] = len(tmpl)
    rep["eval_hits"] = {w: cls["real"].get(w, 0) for w in rep["pages_by_lang"]}      # blocking: real eval set, long,
    rep["eval_hits_bench"] = {w: cls["bench"].get(w, 0) for w in rep["pages_by_lang"]}   # not template text
    rep["eval_hits_template"] = {w: cls["template"].get(w, 0) for w in rep["pages_by_lang"]}
    rep["eval_hits_short"] = {w: cls["short"].get(w, 0) for w in rep["pages_by_lang"]}
    rep["eval_hit_examples"] = examples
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
    for i, root in enumerate(roots):
        for f in sorted(glob.glob(f"{root}/_gen_log_*.jsonl"), key=lambda f: ("_fix" in f, f)):
            for x in open(f, encoding="utf-8"):
                d = json.loads(x)
                if not d.get("skipped"):
                    last[tag(i) + d["name"]] = d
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
        w = p["shard"].split(":", 1)[0] + ":" if ":" in p["shard"] else ""
        for s in st.get("stories") or []:
            story_pages[(p["lang"], story_key.get((w, p["lang"], s), (w, s)))].add(w + p["name"])
            if s not in allowed:
                foreign_story += 1
    if a.printed_out:
        shown = {}
        for p in pages:
            w = shown.setdefault(p["root"], {"packs": {}, "stories": {}})
            if p["stream"].get("pack"):
                w["packs"].setdefault(p["lang"], set()).add(p["stream"]["pack"])
            for s_ in p["stream"].get("stories") or []:
                w["stories"].setdefault(p["lang"], set()).add(s_)
        Path(a.printed_out).write_text(json.dumps({w: {k: {lg: sorted(v) for lg, v in d.items()} for k, d in x.items()}
                                                   for w, x in shown.items()}))
    if a.dups_out:                         # the items printed twice, with where (wave tag:chunk / page)
        Path(a.dups_out).write_text(json.dumps({
            "packs": [{"lang": k[0], "pack": k[1], "units": sorted(map(list, v))} for k, v in pack_units.items() if len(v) > 1],
            "stories": [{"lang": k[0], "story": str(k[1]), "pages": sorted(v)} for k, v in story_pages.items() if len(v) > 1]},
            ensure_ascii=False, indent=1), encoding="utf-8")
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
