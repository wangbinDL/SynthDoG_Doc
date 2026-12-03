"""Fresh topical seeds and book documents for the no-reuse content library (content_v2), disjoint from everything the
legacy packs, the 200k run and the evaluation sets have used.

  seeds : excerpts of national-web documents (FineWeb-2, not news) and of real PDFs (FinePDFs prose) given to the LLM
          as topic inspiration for new packs
  prose : FinePDFs documents laid out by the book pages (one document = one book unit, stream.py)

Excluded: URLs / doc ids of the legacy seed corpus (corpus/<lang>/{web,wiki}.jsonl), the first 600 prose documents
(read by the 200k run's renderers, SDD_POOL_MAX_DOCS=600) and the local prose copy, the real eval sets
(evalset/exclude_docs.txt) and the news pool (printed as news). Seed documents and book documents are disjoint.

  python3 seed_prose.py --pool /mnt/.../datapool/v1 --legacy-corpus /data/synthdog-doc/corpus \
      --news /data/synthdog-doc/content_v2/news_pool --out /data/synthdog-doc/content_v2 --langs hi,ar
Writes <out>/<lang>/prose.jsonl ({_idx, doc_id, url, title, sections}) and <out>/seeds/<lang>.jsonl ({id, src, url, text}).
"""
import argparse
import collections
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthdog_doc.corpus import good_para, is_english  # noqa: E402

from raw_news import is_news  # noqa: E402

LEGACY_PROSE_ROWS = 600
# Book-document spam, high precision only: real documents (policy papers, medical journals, ordinances, minutes) name
# escorts, pornography, payday loans or Viagra too, so the seed spam list is not used here. Counterfeit-goods SEO pages
# (17 of 600 Japanese book documents of the pilot library, "スーパーコピー" on hacked foreign sites; one was printed in
# the 2M rehearsal), casino / adult site names, and keyword stuffing.
PROSE_SPAM = re.compile(r"スーパーコピー|コピー品|激安通販|super ?copy|replica (?:watch|watches|rolex|handbags?|bags?)|"
                        r"fake rolex|高仿|精仿|复刻表|a货|online[- ]?casinos?|casinos? online|slots? online|xvideos|"
                        r"camgirls?|judi (?:online|slot|bola)|togel|deneme bonusu|bahis siteleri|オンラインカジノ|"
                        r"카지노사이트|토토사이트|바카라사이트|博彩网|赌场网", re.I)


def spam_doc(text):
    """True for counterfeit / casino / adult SEO pages and for keyword stuffing: one word pair (one 4-character run for
    space-less scripts) with letters in it making up >= 10 % of the document, at least 30 times. Runs of dots or
    underscores (form blanks, tables of contents) are not counted: real documents look like that."""
    if PROSE_SPAM.search(text):
        return True
    toks = text.split()
    grams = [" ".join(toks[i:i + 2]) for i in range(len(toks) - 1)] if len(toks) > 200 else \
        [text[i:i + 4] for i in range(0, max(0, len(text) - 3), 2)]
    if len(grams) < 100:
        return False
    wordy = [g for g in grams if sum(ch.isalpha() for ch in g) >= 2]
    top = max(collections.Counter(wordy).values()) if wordy else 0
    return top >= 30 and top / len(grams) >= 0.10


def urls_of(path):
    out = set()
    if Path(path).exists():
        for x in open(path, encoding="utf-8"):
            try:
                d = json.loads(x)
            except ValueError:
                continue
            for k in ("url", "doc_id", "id"):
                if d.get(k):
                    out.add(d[k])
    return out


def excerpt(paras, cap=900):
    out, n = [], 0
    for p in paras:
        out.append(p)
        n += len(p)
        if n >= cap:
            break
    return " ".join(out)[:cap]


def one_lang(args):
    lang, pool, legacy_corpus, local_prose, news_dir, exclude, out, n_prose, n_pdf_seeds, n_web_seeds, seed, \
        sample, earlier = args
    rng = random.Random(f"{seed}|{lang}")
    bad = set(exclude)
    for fn in ("web.jsonl", "wiki.jsonl"):
        bad |= urls_of(Path(legacy_corpus) / lang / fn)
    bad |= urls_of(Path(local_prose) / f"{lang}.jsonl")
    bad |= urls_of(Path(news_dir) / f"{lang}.jsonl")
    for cdir in earlier:            # an earlier library (content_v2): its seeds and book documents are not reused
        bad |= urls_of(Path(cdir) / "seeds" / f"{lang}.jsonl")
        bad |= urls_of(Path(cdir) / lang / "prose.jsonl")
    if sample != "prose_sample.jsonl":   # the 200k run read the first rows of the original sample: exclude them by id
        with open(Path(pool) / lang / "prose_sample.jsonl", encoding="utf-8") as fh:
            for k, line in zip(range(LEGACY_PROSE_ROWS), fh):
                d = json.loads(line)
                bad |= {d.get("doc_id"), d.get("url")}
    st = {"legacy_excluded": len(bad)}
    # --- FinePDFs prose: rows past the 200k run's window, minus everything above
    prose_rows, n_seen = [], 0
    f = Path(pool) / lang / sample
    if f.exists():
        with open(f, encoding="utf-8") as fh:
            for k, line in enumerate(fh):
                d = json.loads(line)
                if k < LEGACY_PROSE_ROWS and sample == "prose_sample.jsonl":
                    bad.add(d.get("doc_id"))
                    bad.add(d.get("url"))
                    continue
                n_seen += 1
                if d.get("doc_id") in bad or d.get("url") in bad:
                    continue
                if spam_doc(" ".join(p for sct in d.get("sections") or [] for p in sct.get("paras") or [])):
                    st["spam_dropped"] = st.get("spam_dropped", 0) + 1
                    continue
                prose_rows.append(d)
    rng.shuffle(prose_rows)
    st["prose_candidates"] = len(prose_rows)
    book, pdf_seeds = prose_rows[:n_prose], prose_rows[n_prose:n_prose + n_pdf_seeds]
    (Path(out) / lang).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / lang / "prose.jsonl", "w", encoding="utf-8") as fh:
        for i, d in enumerate(book):
            fh.write(json.dumps(dict(d, _idx=i), ensure_ascii=False) + "\n")
    seeds = []
    for d in pdf_seeds:
        paras = [p for sct in d.get("sections") or [] for p in sct.get("paras") or [] if good_para(p, 60)]
        if paras:
            seeds.append({"id": d.get("doc_id"), "src": "finepdfs", "url": d.get("url"),
                          "text": ((d.get("title") or "") + ". " if d.get("title") else "") + excerpt(paras)})
    # --- FineWeb-2 national-web documents that are not news
    f = Path(pool) / lang / "fineweb_docs.parquet"
    web = []
    if f.exists():
        pf = pq.ParquetFile(f)
        cols = [c for c in ("id", "url", "text") if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=8000, columns=cols):
            for r in batch.to_pylist():
                url = r.get("url") or ""
                if url in bad or r.get("id") in bad or is_news(url, lang):
                    continue
                paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n+", r.get("text") or "")]
                paras = [p for p in paras if good_para(p, 60) and not is_english(p, lang)]
                if len(paras) < 3 or sum(len(p) for p in paras) < 800:
                    continue
                web.append({"id": r.get("id"), "src": "fineweb2", "url": url, "text": excerpt(paras)})
            if len(web) >= n_web_seeds * 4:
                break
    rng.shuffle(web)
    seeds += web[:n_web_seeds]
    rng.shuffle(seeds)
    (Path(out) / "seeds").mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "seeds" / f"{lang}.jsonl", "w", encoding="utf-8") as fh:
        for s in seeds:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    st.update(prose=len(book), pdf_seeds=len(pdf_seeds), web_seeds=min(len(web), n_web_seeds), seeds=len(seeds))
    return lang, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--legacy-corpus", default="/data/synthdog-doc/corpus")
    ap.add_argument("--local-prose", default="/data/synthdog-doc/pool_prose")
    ap.add_argument("--news", default="/data/synthdog-doc/content_v2/news_pool")
    ap.add_argument("--exclude", default="/data/synthdog-doc/evalset/exclude_docs.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--prose", type=int, default=600)
    ap.add_argument("--pdf-seeds", type=int, default=800)
    ap.add_argument("--web-seeds", type=int, default=1600)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1129)
    ap.add_argument("--sample", default="prose_sample.jsonl", help="FinePDFs prose sample file in <pool>/<lang>/")
    ap.add_argument("--earlier", default="", help="earlier content libraries whose seeds / book documents are excluded")
    a = ap.parse_args()
    excl = set(Path(a.exclude).read_text(encoding="utf-8").split()) if Path(a.exclude).exists() else set()
    langs = a.langs.split(",")
    stats = {}
    with ProcessPoolExecutor(min(a.procs, len(langs))) as ex:
        jobs = [(lg, a.pool, a.legacy_corpus, a.local_prose, a.news, excl, a.out, a.prose, a.pdf_seeds, a.web_seeds,
                 a.seed, a.sample, [x for x in a.earlier.split(",") if x]) for lg in langs]
        for lang, st in ex.map(one_lang, jobs):
            stats[lang] = st
            print(lang, json.dumps(st), flush=True)
    (Path(a.out) / "seeds" / "_stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print("SEED_PROSE_DONE", flush=True)


if __name__ == "__main__":
    main()
