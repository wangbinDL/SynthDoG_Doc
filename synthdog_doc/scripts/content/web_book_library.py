"""Replacement book library for the 2M v2 run (step 3): clean long-form documents to print as book pages instead of
the garbled FinePDFs documents.

Sources (JFS processed/synthdog_doc):
  FineWeb-2 web pool  datapool/v2/<lang>/fineweb_docs.parquet (zh-Hans zh-Hant ja ar th bn ur), else datapool/v1;
                      English has no web pool: FinePDFs rows of datapool/v1/en/prose_sample_2m.jsonl that the run
                      has not used.
Filter, per language (worker processes):
  not news (raw_news.is_news), not excluded (eval-set ids / urls, legacy corpus, pool_prose, content_v2 seeds / prose /
  news, every content_2m news pool, the 2M library's prose and seeds, the 200k run's window -- as seed_prose.py), not
  spam (seed_prose.spam_doc); lines -> sections: heading-like short lines start a section (the first one is the title),
  paragraphs pass corpus.good_para(p, 40) and are not English (non-English languages); >= 4 paragraphs; paragraph
  characters 3,000-30,000 (zh / ja 1,500-15,000; longer documents cut at a paragraph); at most 30 % of the lines dropped
  as boilerplate; no extraction-damage marker (eval_quantify.doc_markers).
LLM check (GPT-6.1 Sol, mid key route pool): clean / minor / garbled + 'coherent running prose' + a title when the
document has none; kept: clean and prose. Candidates are judged in a random order until --want documents of a language
are kept. Resumable (judged candidates in <out>/_judged/<lang>.jsonl).
Writes <out>/<lang>/prose.jsonl ({doc_id, url, title, sections, src, _idx}, the library row format) and <out>/_stats.json.

  python3 web_book_library.py --out <jfs>/content_2m/library_web --want heavy=6000,other=2500,en=2000 [--langs ..]
  --probe N: judge N candidates per language and report the yields only (no library written)
"""
import argparse
import json
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scale2m"))
from raw_news import is_news  # noqa: E402
from seed_prose import LEGACY_PROSE_ROWS, spam_doc, urls_of  # noqa: E402
from synthdog_doc import llm  # noqa: E402
from synthdog_doc.corpus import good_para, is_english  # noqa: E402
from synthdog_doc.judge import LNAME  # noqa: E402
from eval_quantify import BROKEN, doc_markers  # noqa: E402

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")
C = J / "content_2m"
V2_LANGS = {"zh-Hans", "zh-Hant", "ja", "ar", "th", "bn", "ur"}
HEAVY = {"ar", "ur", "bn", "th", "fa", "hi", "ko", "zh-Hans", "zh-Hant", "ja"}
CJK = {"zh-Hans", "zh-Hant", "ja"}
LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it".split(",")
END_PUNCT = re.compile("[.!?。！？؟।॥:;,،…»\"”)）」』]$")

PROMPT = """You check web documents that will be typeset as chapters of {lname} books for OCR training data: the
printed page will show exactly this text and the ground truth is this text.

verdict:
- "clean": normal {lname} text (rare typos are fine; technical terms and foreign words are fine)
- "minor": a few isolated artifacts (one broken word, a stray symbol), otherwise correct
- "garbled": systematic damage, e.g. missing / misplaced diacritics, vowel signs or tone marks; letters swapped or
  dropped; words run together or spaces inside words; non-words or word salad; mojibake; wrong script; machine
  translation gibberish
prose: true only if it is coherent running text a book chapter could contain (article, essay, story, report,
explanation, history, guide written in sentences); false for product or price listings, navigation / menus, link or
tag lists, forum or comment dumps, ads, SEO keyword text, lists of short unrelated items, adult or gambling content.
title: a short chapter title in {lname} that fits the text (always give one).

Return ONLY a JSON object: {{"verdict": "clean" | "minor" | "garbled", "prose": true | false, "reason": "a few words",
"title": "..."}}

TEXT:
<<<
{text}
>>>"""
_lock = threading.Lock()


def exclusions(lang, exclude_file):
    bad = set(Path(exclude_file).read_text(encoding="utf-8").split()) if Path(exclude_file).exists() else set()
    for fn in ("web.jsonl", "wiki.jsonl"):
        bad |= urls_of(Path("/data/synthdog-doc/corpus") / lang / fn)
    bad |= urls_of(Path("/data/synthdog-doc/pool_prose") / f"{lang}.jsonl")
    v2 = Path("/data/synthdog-doc/content_v2")
    bad |= urls_of(v2 / "news_pool" / f"{lang}.jsonl") | urls_of(v2 / "seeds" / f"{lang}.jsonl") | urls_of(v2 / lang / "prose.jsonl")
    for d in sorted(C.glob("news_pool*")):
        bad |= urls_of(d / f"{lang}.jsonl")
    lib = C / "library"
    for f in (lib / lang / "prose.jsonl", lib / "seeds" / f"{lang}.jsonl", lib / "seeds" / "extra" / f"{lang}.jsonl"):
        bad |= urls_of(f)
    return bad - {None, ""}


def heading_like(s):
    return 2 <= len(s) <= 80 and not END_PUNCT.search(s) and sum(ch.isalpha() for ch in s) >= 0.5 * len(s)


def to_row(lang, rid, url, text):
    """FineWeb text -> library row, or (None, reason)."""
    text = text.replace("­", "")
    lines = [re.sub(r"\s+", " ", x).strip() for x in re.split(r"\n+", text)]
    lines = [x for x in lines if x]
    if not lines:
        return None, "empty"
    sections, cur, title, dropped = [], {"heading": "", "paras": []}, "", 0
    for x in lines:
        if good_para(x, 40) and (lang == "en" or not is_english(x, lang)):
            cur["paras"].append(x)
        elif heading_like(x):
            if cur["paras"]:
                sections.append(cur)
                cur = {"heading": x, "paras": []}
            elif not title and not sections:
                title = x
            else:
                cur["heading"] = x
        else:
            dropped += 1
    if cur["paras"]:
        sections.append(cur)
    paras = [p for s in sections for p in s["paras"]]
    lo, hi = (1500, 15000) if lang in CJK else (3000, 30000)
    n = sum(len(p) for p in paras)
    if len(paras) < 4:
        return None, "few_paras"
    if n < lo:
        return None, "short"
    if dropped > 0.3 * len(lines):
        return None, "boilerplate"
    if any(v for k, v in doc_markers(lang, "\n".join(paras)).items() if k in BROKEN):
        return None, "marker"
    if spam_doc(" ".join(paras)):
        return None, "spam"
    if n > hi:                                   # cut at a paragraph
        out, m = [], 0
        for s in sections:
            keep = []
            for p in s["paras"]:
                if m + len(p) > hi and m >= lo:
                    break
                keep.append(p)
                m += len(p)
            if keep:
                out.append({"heading": s["heading"], "paras": keep})
            if m + 1 > hi:
                break
        sections = out
    return {"doc_id": rid, "url": url, "title": title, "sections": sections}, "ok"


def candidates(args):
    """Filtered candidate rows of one language, shuffled (at most cap)."""
    lang, cap, seed, exclude_file = args
    bad = exclusions(lang, exclude_file)
    st = Counter()
    rows = []
    if lang == "en":
        pool = J / "datapool" / "v1" / "en"
        with open(pool / "prose_sample.jsonl", encoding="utf-8") as fh:      # the 200k run's window
            for _, line in zip(range(LEGACY_PROSE_ROWS), fh):
                d = json.loads(line)
                bad |= {d.get("doc_id"), d.get("url")}
        for line in open(pool / "prose_sample_2m.jsonl", encoding="utf-8"):
            d = json.loads(line)
            st["seen"] += 1
            if d.get("doc_id") in bad or d.get("url") in bad:
                st["excluded"] += 1
                continue
            text = "\n".join(([d["title"]] if d.get("title") else []) +
                             [x for s in d.get("sections") or [] for x in ([s["heading"]] if s.get("heading") else []) + (s.get("paras") or [])])
            row, why = to_row(lang, d.get("doc_id"), d.get("url"), text)
            st[why] += 1
            if row:
                row["src"] = "finepdfs"
                rows.append(row)
    else:
        f = J / "datapool" / ("v2" if lang in V2_LANGS else "v1") / lang / "fineweb_docs.parquet"
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=8000, columns=["id", "url", "text"]):
            for r in batch.to_pylist():
                st["seen"] += 1
                url = r.get("url") or ""
                if url in bad or r.get("id") in bad:
                    st["excluded"] += 1
                    continue
                if is_news(url, lang):
                    st["news"] += 1
                    continue
                row, why = to_row(lang, r.get("id"), url, r.get("text") or "")
                st[why] += 1
                if row:
                    row["src"] = "fineweb2"
                    rows.append(row)
            if len(rows) >= cap * 3:             # enough to draw from; later rows stay untouched
                break
    random.Random(f"{seed}|{lang}").shuffle(rows)
    return lang, rows[:cap], dict(st)


def judge(lang, row):
    paras = [p for s in row["sections"] for p in s["paras"]]
    text = "\n".join(paras)
    if len(text) > 3000:                         # a window from a seeded random paragraph
        rng = random.Random(f"web|{lang}|{row['doc_id']}")
        i = rng.randrange(0, max(1, len(paras) - 3))
        text = "\n".join(paras[i:])[:3000]
    obj = {"verdict": "error"}
    for _ in range(3):
        try:
            raw, _ = llm.call("pool:sol", PROMPT.format(lname=LNAME[lang], text=text), max_tokens=4000, effort="low",
                              key="mid", json_mode=True, timeout=300)
            obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
            if obj.get("verdict") in ("clean", "minor", "garbled"):
                break
        except Exception as e:  # noqa: BLE001
            obj = {"verdict": "error", "reason": repr(e)[:200]}
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--want", default="heavy=6000,other=2500,en=2000")
    ap.add_argument("--probe", type=int, default=0)
    ap.add_argument("--threads", type=int, default=384)
    ap.add_argument("--seed", type=int, default=1202)
    ap.add_argument("--exclude", default="/data/synthdog-doc/evalset/exclude_docs.txt")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "_judged").mkdir(parents=True, exist_ok=True)
    langs = a.langs.split(",")
    w = dict(x.split("=") for x in a.want.split(","))
    want = {lg: a.probe or int(w["en"] if lg == "en" else w["heavy"] if lg in HEAVY else w["other"]) for lg in langs}
    cap = {lg: (a.probe if a.probe else int(want[lg] * 2.5)) for lg in langs}
    pools, stats = {}, {}
    with ProcessPoolExecutor(len(langs)) as ex:
        for lg, rows, st in ex.map(candidates, [(lg, cap[lg], a.seed, a.exclude) for lg in langs]):
            pools[lg], stats[lg] = rows, {"filter": st, "candidates": len(rows)}
            print(f"CANDIDATES {lg} {len(rows)} {st}", flush=True)
    judged = {}
    for lg in langs:
        judged[lg] = {}
        f = out / "_judged" / f"{lg}.jsonl"
        if f.exists():
            for x in open(f, encoding="utf-8"):
                r = json.loads(x)
                if r["verdict"] != "error":
                    judged[lg][r["doc_id"]] = r
    kept = {lg: [r for r in pools[lg] if (judged[lg].get(r["doc_id"]) or {}).get("keep")] for lg in langs}
    llm.set_pool_cap("sol", max(8, a.threads // 4))

    def work(lg, row):
        with _lock:
            if len(kept[lg]) >= want[lg]:
                return
        obj = judge(lg, row)
        keep = obj.get("verdict") == "clean" and obj.get("prose") is True
        rec = {"doc_id": row["doc_id"], "verdict": obj.get("verdict"), "prose": obj.get("prose"),
               "reason": obj.get("reason"), "title": obj.get("title"), "keep": keep}
        with _lock:
            with open(out / "_judged" / f"{lg}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            judged[lg][row["doc_id"]] = rec
            if keep and len(kept[lg]) < want[lg]:
                kept[lg].append(row)

    todo = [(lg, r) for lg in langs for r in pools[lg] if r["doc_id"] not in judged[lg]]
    random.Random(a.seed).shuffle(todo)
    print(f"to judge up to {len(todo)}", flush=True)
    with ThreadPoolExecutor(a.threads) as ex:
        for k, _ in enumerate(ex.map(lambda j: work(*j), todo), 1):
            if k % 2000 == 0:
                print(f"judged {k}: kept " + " ".join(f"{lg}={len(kept[lg])}" for lg in langs), flush=True)
    for lg in langs:
        c = Counter((r["verdict"], r["prose"]) for r in judged[lg].values())
        n = len(judged[lg])
        stats[lg].update(judged=n, kept=len(kept[lg]), want=want[lg],
                         yield_=round(sum(1 for r in judged[lg].values() if r["keep"]) / max(1, n), 3),
                         verdicts={f"{v}|{p}": k for (v, p), k in c.items()})
        print(f"WEBLIB {lg:8s} judged {n} kept {len(kept[lg])} / {want[lg]} yield {stats[lg]['yield_']} "
              f"{stats[lg]['verdicts']}", flush=True)
        if a.probe:
            continue
        (out / lg).mkdir(parents=True, exist_ok=True)
        tmp = out / lg / "prose.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for i, row in enumerate(kept[lg]):
                t = row["title"] or (judged[lg][row["doc_id"]].get("title") or "").strip()[:120]
                fh.write(json.dumps(dict(row, title=t, _idx=i), ensure_ascii=False) + "\n")
        tmp.replace(out / lg / "prose.jsonl")
    (out / ("_probe_stats.json" if a.probe else "_stats.json")).write_text(json.dumps(stats, ensure_ascii=False, indent=1),
                                                                          encoding="utf-8")
    print("WEB_BOOK_LIBRARY_DONE", flush=True)


if __name__ == "__main__":
    main()
