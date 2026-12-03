"""Near-duplicate audit of the no-reuse content library (content_v2) before rendering.

Text units are every string of a pack / news story / book document that a page builder may print, split into
paragraphs (>= 40 characters after normalisation: whitespace folded, digits folded); short blocks (titles, captions,
slide bullets, options) are covered by exact fingerprints of >= 12 characters. Each unit of the new library is checked
against three references and against the rest of the new library:

  legacy : the legacy packs read by the 200k run and the synthetic eval sets (content/<lang>/*.jsonl)
  eval   : the text of the synthetic eval sets (bench900 / bench1080 GT) and of the real eval set (release/v1 GT)
  self   : the other documents of content_v2 (the same paragraph in two documents would be printed twice)

Paragraphs: MinHash over character 5-grams (neardup.py, 64 permutations, 16 bands, Jaccard >= 0.6).
Short blocks: exact match of the normalised text (boilerplate like "Answer all questions" is reported separately,
it is page furniture, not body text).

  python3 audit_neardup.py --content /data/synthdog-doc/content_v2 --legacy /data/synthdog-doc/content \
      --eval /data/synthdog-doc/bench/bench900,/data/synthdog-doc/bench/bench1080 --out audit.json --procs 20
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthdog_doc.neardup import LSH, MinHasher, jaccard_est  # noqa: E402

KINDS = ["paper", "exam", "ppt", "report", "lesson", "feature", "news", "prose"]
PARA_MIN, SHORT_MIN, THR = 40, 12, 0.6
_WS = re.compile(r"\s+")
_DIG = re.compile(r"\d")


def norm(t):
    t = unicodedata.normalize("NFKC", str(t or "")).lower()
    return _DIG.sub("0", _WS.sub(" ", t).strip())


# metadata and labels drawn from small closed sets (section names, kickers, dates, currencies, exchanges, ratings) are
# page furniture by design, not body text
SKIP_KEYS = {"url", "domain", "date", "src", "photo_topic", "layout", "format", "type", "kind", "chart", "figure_kind",
             "section", "kicker", "dateline", "is_news", "source_kind", "orig_title", "currency", "exchange", "rating",
             "sector", "report_type", "level", "subject", "author_role", "duration_minutes", "max_marks", "marks",
             "marks_each", "has_figure", "photo_brief", "series_names", "x_label", "y_label", "unit", "doc_id",
             "after_paragraph_hint"}   # placement hint of an equation / figure, never printed


# conventional text of the genre that real documents of one kind share too (exam rubrics, financial line items,
# disclaimers, affiliations, reference entries of standard works, textbook formulas): reported apart from body text
FURNITURE = {"instructions", "instruction", "institution", "exam_title", "fin_rows", "disclaimer", "analysts",
             "current_price", "target_price", "affiliations", "authors", "references", "latex", "keywords", "broker",
             "ticker", "company", "presenter", "organization", "contact", "author", "title_sec"}


def strings(x, key=None):
    """(field, text) for every printable string of a pack (keys starting with "_" are provenance, skipped)."""
    if isinstance(x, str):
        yield key, x
    elif isinstance(x, list):
        for v in x:
            yield from strings(v, key)
    elif isinstance(x, dict):
        for k, v in x.items():
            if not str(k).startswith("_") and k not in SKIP_KEYS:
                yield from strings(v, k)


def units(row):
    """(long paragraphs as (is_furniture, text), short blocks) of one document, normalised."""
    longs, shorts = [], []
    for key, s in strings(row):
        for part in re.split(r"\n+", s):
            n = norm(part)
            if len(n) >= PARA_MIN:
                longs.append((key in FURNITURE, n))
            elif len(n) >= SHORT_MIN:
                shorts.append(n)
    return longs, shorts


def fp(t):
    return hashlib.blake2b(t.encode("utf-8"), digest_size=8).hexdigest()


def read_rows(path):
    out = []
    if path.exists():
        for x in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(x))
            except ValueError:
                pass
    return out


def lang_job(args):
    lang, content, legacy, eval_dirs = args
    mh = MinHasher(64)
    lsh = LSH(16)
    sigs, owner = {}, {}
    short_ref = defaultdict(set)
    # references: legacy packs and eval GT text
    for kind in KINDS:
        for r in read_rows(Path(legacy) / lang / f"{kind}.jsonl"):
            lo, sh = units(r)
            for i, (_, t) in enumerate(lo):
                key = f"L|{kind}|{r.get('_idx')}|{i}"
                sigs[key] = mh.signature(t)
                lsh.add(key, sigs[key])
            for t in sh:
                short_ref[fp(t)].add("legacy")
    for ed in eval_dirs:
        g = Path(ed) / "omnidocbench_gt.json"
        if not g.exists():
            continue
        for page in json.loads(g.read_text(encoding="utf-8")):
            name = (page.get("page_info") or {}).get("image_path") or ""
            if f"__{lang}__" not in name:
                continue
            for bi, b in enumerate(page.get("layout_dets") or []):
                t = norm(b.get("text") or "")
                if len(t) >= PARA_MIN:
                    key = f"E|{Path(ed).name}|{name}|{bi}"
                    sigs[key] = mh.signature(t)
                    lsh.add(key, sigs[key])
                elif len(t) >= SHORT_MIN:
                    short_ref[fp(t)].add("eval")
    # the new library, document by document: query first (references + earlier new documents), then add
    st = defaultdict(Counter)
    examples = defaultdict(list)
    short_seen = defaultdict(set)
    for kind in KINDS:
        for r in read_rows(Path(content) / lang / f"{kind}.jsonl"):
            if kind == "news" and r.get("is_news") is False:
                continue
            doc = f"N|{kind}|{r.get('_idx')}"
            lo, sh = units(r)
            own = []
            for i, (furn, t) in enumerate(lo):
                s = mh.signature(t)
                pre = "furn_" if furn else ""
                st[kind][pre + "paras"] += 1
                hit = None
                for c in lsh.query(s):
                    if c.startswith(doc + "|"):
                        continue
                    if jaccard_est(s, sigs[c]) >= THR:
                        hit = c
                        break
                if hit:
                    src = {"L": "legacy", "E": "eval", "N": "self"}[hit[0]]
                    st[kind][f"{pre}near_{src}"] += 1
                    if len(examples[(kind, pre + src)]) < 3:
                        examples[(kind, pre + src)].append({"text": t[:160], "match": hit})
                own.append((f"{doc}|{i}", s))
            for key, s in own:                      # added after the document's own queries
                sigs[key] = s
                lsh.add(key, s)
            for t in set(sh):
                h = fp(t)
                st[kind]["shorts"] += 1
                if "eval" in short_ref.get(h, ()):
                    st[kind]["short_eval"] += 1
                if "legacy" in short_ref.get(h, ()):
                    st[kind]["short_legacy"] += 1
                if short_seen[h]:
                    st[kind]["short_self"] += 1
                short_seen[h].add(doc)
    rep_short = Counter({h: len(d) for h, d in short_seen.items() if len(d) > 1})
    return lang, {k: dict(v) for k, v in st.items()}, {f"{k}|{s}": v for (k, s), v in examples.items()}, \
        rep_short.most_common(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--content", required=True)
    ap.add_argument("--legacy", default="/data/synthdog-doc/content")
    ap.add_argument("--eval", default="/data/synthdog-doc/bench/bench900,/data/synthdog-doc/bench/bench1080,"
                                      "/data/synthdog-doc/evalset/release/v1")
    ap.add_argument("--langs", default="en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=20)
    a = ap.parse_args()
    evals = [e for e in a.eval.split(",") if e]
    res = {}
    with ProcessPoolExecutor(a.procs) as ex:
        for lang, st, exs, rep in ex.map(lang_job, [(lg, a.content, a.legacy, evals) for lg in a.langs.split(",")]):
            res[lang] = {"stats": st, "examples": exs, "top_repeated_short_blocks": rep}
            tot = Counter()
            for v in st.values():
                tot.update(v)
            print(lang, json.dumps(dict(tot)), flush=True)
    total = defaultdict(Counter)
    for lang, r in res.items():
        for kind, v in r["stats"].items():
            total[kind].update(v)
    summary = {k: dict(v, **{f"{pre}rate_{src}": round(v[f"{pre}near_{src}"] / max(1, v[f"{pre}paras"]), 4)
                             for pre in ("", "furn_") for src in ("self", "legacy", "eval")})
               for k, v in total.items()}
    Path(a.out).write_text(json.dumps({"summary": summary, "per_lang": res}, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    for k, v in summary.items():
        print(k, json.dumps(v), flush=True)
    print("AUDIT_DONE", flush=True)


if __name__ == "__main__":
    main()
