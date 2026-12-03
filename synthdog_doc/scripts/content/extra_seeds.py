"""Append-only extra seeds (seeds/extra/<lang>.jsonl, read by gen_packs.job_list for positions past the main list) for
languages whose main seed list is too short for the job indices of the 2M run. Disjoint from the main seeds, the book
documents, the news pools and the legacy / eval material; same quality and spam rules as seed_prose.py.

  python3 extra_seeds.py --pool <jfs>/datapool/v1 --seeds <jfs>/content_2m/library/seeds --prose <jfs>/content_2m/library \
      --web ur=20000,bn=20000,*=5000 --pdf en=13000 --sample prose_sample_2m.jsonl
"""
import argparse
import json
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_packs import SPAM  # noqa: E402
from raw_news import is_news  # noqa: E402
from seed_prose import excerpt, spam_doc, urls_of  # noqa: E402
from synthdog_doc.corpus import good_para, is_english  # noqa: E402

LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it"


def per_lang(spec):
    out = {}
    for x in (spec or "").split(","):
        if x:
            k, v = x.split("=")
            out[k] = int(v)
    return out


def one(args):
    lang, pool, seeds_dir, prose_dir, n_web, n_pdf, sample, seed = args
    bad = urls_of(Path(seeds_dir) / f"{lang}.jsonl") | urls_of(Path(prose_dir) / lang / "prose.jsonl")
    out, st = [], {"web": 0, "pdf": 0}
    if n_pdf:
        rows = []
        for line in open(Path(pool) / lang / sample, encoding="utf-8"):
            d = json.loads(line)
            if d.get("doc_id") in bad or d.get("url") in bad:
                continue
            text = " ".join(p for sct in d.get("sections") or [] for p in sct.get("paras") or [])
            if spam_doc(text):
                continue
            rows.append(d)
        random.Random(f"{seed}|{lang}|extra-pdf").shuffle(rows)
        for d in rows[:n_pdf]:
            paras = [p for sct in d.get("sections") or [] for p in sct.get("paras") or [] if good_para(p, 60)]
            if paras:
                out.append({"id": d.get("doc_id"), "src": "finepdfs", "url": d.get("url"),
                            "text": ((d.get("title") or "") + ". " if d.get("title") else "") + excerpt(paras)})
                st["pdf"] += 1
    f = Path(pool) / lang / "fineweb_docs.parquet"
    if n_web and f.exists():
        web = []
        pf = pq.ParquetFile(f)
        cols = [c for c in ("id", "url", "text") if c in pf.schema_arrow.names]
        groups = list(range(pf.num_row_groups))
        random.Random(f"{seed}|{lang}|extra-web").shuffle(groups)    # later row groups than the main seeds read first
        for g in groups:
            for r in pf.read_row_group(g, columns=cols).to_pylist():
                url = r.get("url") or ""
                if url in bad or r.get("id") in bad or is_news(url, lang) or SPAM.search(url + " " + (r.get("text") or "")[:3000]):
                    continue
                paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n+", r.get("text") or "")]
                paras = [p for p in paras if good_para(p, 60) and not is_english(p, lang)]
                if len(paras) < 3 or sum(len(p) for p in paras) < 800:
                    continue
                web.append({"id": r.get("id"), "src": "fineweb2", "url": url, "text": excerpt(paras)})
            if len(web) >= n_web * 2:
                break
        random.Random(f"{seed}|{lang}|extra-web").shuffle(web)
        out += web[:n_web]
        st["web"] = min(len(web), n_web)
    (Path(seeds_dir) / "extra").mkdir(parents=True, exist_ok=True)
    with open(Path(seeds_dir) / "extra" / f"{lang}.jsonl", "w", encoding="utf-8") as fh:
        for s in out:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    return lang, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--seeds", required=True, help="seed directory of the library (extra/ is written under it)")
    ap.add_argument("--prose", required=True, help="content root whose <lang>/prose.jsonl book documents are excluded")
    ap.add_argument("--web", default="*=5000")
    ap.add_argument("--pdf", default="")
    ap.add_argument("--sample", default="prose_sample_2m.jsonl")
    ap.add_argument("--langs", default=LANGS)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1130)
    a = ap.parse_args()
    web, pdf = per_lang(a.web), per_lang(a.pdf)
    jobs = [(lg, a.pool, a.seeds, a.prose, web.get(lg, web.get("*", 0)), pdf.get(lg, pdf.get("*", 0)), a.sample, a.seed)
            for lg in a.langs.split(",")]
    with ProcessPoolExecutor(a.procs) as ex:
        for lang, st in ex.map(one, jobs):
            print(lang, json.dumps(st), flush=True)
    print("EXTRA_SEEDS_DONE", flush=True)


if __name__ == "__main__":
    main()
