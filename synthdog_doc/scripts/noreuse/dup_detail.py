"""What the repeated body paragraphs of a no-reuse render are: for every paragraph fingerprint printed on more than one
page (verify_noreuse.py's rule), its text, block category, how many documents it spans, and whether the text is a field
of the content library (and of how many packs) or comes from the page templates.

  python3 dup_detail.py --root <render root> --content /data/synthdog-doc/content_v2 --out dup_detail.json --procs 30
"""
import argparse
import collections
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_noreuse import BODY_SKIP, fp, norm  # noqa: E402

KINDS = ["paper", "exam", "ppt", "report", "lesson", "feature", "news", "prose"]


def scan(path):
    out = []
    for r in pq.read_table(path, columns=["name", "doc_type", "lang", "odb", "meta"]).to_pylist():
        odb, meta = json.loads(r["odb"]), json.loads(r["meta"])
        doc = (Path(path).stem, (meta.get("stream") or {}).get("doc"))
        for b in odb["layout_dets"]:
            if b["category_type"] in BODY_SKIP:
                continue
            t = norm(b.get("text") or "")
            if len(t) >= 40:
                out.append((r["lang"], fp(t), r["name"], r["doc_type"], doc, b["category_type"], t))
    return out


def strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)
    elif isinstance(x, dict):
        for k, v in x.items():
            if not str(k).startswith("_"):
                yield from strings(v)


def lang_index(args):
    content, lang, wanted = args
    hits = collections.defaultdict(set)
    for kind in KINDS:
        p = Path(content) / lang / f"{kind}.jsonl"
        if not p.exists():
            continue
        for x in open(p, encoding="utf-8"):
            try:
                r = json.loads(x)
            except ValueError:
                continue
            for s in strings(r):
                for part in s.split("\n"):
                    t = norm(part)
                    if len(t) >= 40 and fp(t) in wanted:
                        hits[fp(t)].add(f"{kind}:{r.get('_idx')}")
    return lang, {h: sorted(v) for h, v in hits.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--content", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=30)
    a = ap.parse_args()
    files = sorted(glob.glob(f"{a.root}/shards/*.parquet"))
    occ = collections.defaultdict(list)
    with ProcessPoolExecutor(a.procs) as ex:
        for res in ex.map(scan, files, chunksize=4):
            for lang, h, name, dt, doc, cat, t in res:
                occ[(lang, h)].append((name, dt, doc, cat, t))
    dups = {k: v for k, v in occ.items() if len({o[0] for o in v}) > 1}
    wanted = collections.defaultdict(set)
    for lang, h in dups:
        wanted[lang].add(h)
    src = {}
    with ProcessPoolExecutor(min(a.procs, 20)) as ex:
        for lang, hits in ex.map(lang_index, [(a.content, lg, wanted[lg]) for lg in wanted]):
            src[lang] = hits
    rows, summ = [], collections.defaultdict(collections.Counter)
    for (lang, h), v in dups.items():
        pages = {o[0] for o in v}
        docs = {o[2] for o in v}
        packs = src.get(lang, {}).get(h, [])
        origin = "template" if not packs else ("one_pack" if len(packs) == 1 else "several_packs")
        span = "one_document" if len(docs) == 1 else "several_documents"
        dt = collections.Counter(o[1] for o in v).most_common(1)[0][0]
        extra = len(pages) - 1                      # page occurrences beyond the first
        summ[dt][f"{origin}|{span}"] += extra
        summ[dt]["extra_total"] += extra
        rows.append({"lang": lang, "doc_type": dt, "cat": v[0][3], "pages": len(pages), "documents": len(docs),
                     "origin": origin, "span": span, "packs": packs[:5], "text": v[0][4][:160],
                     "examples": sorted(pages)[:3]})
    rows.sort(key=lambda r: -r["pages"])
    rep = {"distinct_repeated": len(rows), "by_type": {k: dict(v) for k, v in sorted(summ.items())},
           "by_origin": dict(collections.Counter(f"{r['origin']}|{r['span']}" for r in rows)),
           "by_cat": dict(collections.Counter(r["cat"] for r in rows)), "rows": rows}
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("distinct_repeated", "by_type", "by_origin", "by_cat")}, ensure_ascii=False))
    print("DUP_DETAIL_DONE", flush=True)


if __name__ == "__main__":
    main()
