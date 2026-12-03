"""Real news articles for the no-reuse content library: FineWeb-2 (from the JFS data pool) filtered to national news
sites, plus C4 realnewslike for English. Output: <out>/<lang>.jsonl with {id, url, domain, date, paras, chars, src}.

A document counts as news when its host is on the language's news-domain list, or when it sits under a national
country TLD and its URL path looks like an article (dated path, /news/, /article/ ...). Real eval-set URLs are excluded.

  python3 raw_news.py --pool /mnt/.../datapool/v1 --out /mnt/.../content_v2/raw_news --langs hi,ar --cap 20000
  python3 raw_news.py --c4 /data/.../c4_realnewslike --out ... --langs en --cap 20000
"""
import argparse
import glob
import gzip
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthdog_doc.corpus import good_para, is_english  # noqa: E402
from synthdog_doc.langs import LANGS  # noqa: E402

NEWS_PATH = re.compile(r"/(19|20)\d\d/[01]?\d/|/news/|/article|/story/|/stories/|/politic|/world/|/nation|/economy|"
                       r"/business/|/sport|/culture/|/society/|/local/|/region|/\d{6,}|\.html?$|/haber|/noticia|"
                       r"/actualit|/nachrichten|/notizie|/berita|/khabar|/samachar|/news-", re.I)
BAD_PATH = re.compile(r"/tag/|/tags/|/category/|/search|/author/|/page/\d|/forum|/shop|/product|/login|/wiki/", re.I)
# sites the news editor rejected most often in the 2M rehearsal (wave w01, 2026-11-30: travel / price comparison, Q&A,
# document hosting, shops, blogs, report stores) -- they matched the national-TLD + article-path rule, not news
NON_NEWS_HOST = re.compile(r"tripadvisor|docplayer|slideplayer|jetcost|hotelscombined|superprof|emagister|"
                           r"iask\.sina|oshiete\.goo|okwave|qa\.mamari|chiebukuro|zhidao\.baidu|wenwen|answers\.|"
                           r"amazon\.|ebay\.|rakuten\.|aliexpress|kyobobook|reportworld|reportshop|happycampus|"
                           r"pensador|decitre|buch7|mamiweb|vogelforen|infourok|findpatent|doktornarabote|become\.co\.jp|"
                           r"ubook\.reader|book\.tianya|mypaper\.pchome|promotions\.co\.th|giraitalia|honestdocs|"
                           r"(^|\.)blogs?\.|classic-blog|screensavers|mp3\.zing", re.I)


def host_of(url):
    try:
        h = url.split("/")[2].lower()
    except IndexError:
        return ""
    return h[4:] if h.startswith("www.") else h


def is_news(url, lang):
    L = LANGS[lang]
    h = host_of(url)
    if not h or BAD_PATH.search(url) or NON_NEWS_HOST.search(h):
        return False
    if any(h == d or h.endswith("." + d) for d in L.news_domains):
        return True
    return any(h.endswith(t) for t in L.country_tlds) and bool(NEWS_PATH.search(url))


def paras_of(text, lang):
    out, seen = [], set()
    for p in re.split(r"\n+", text or ""):
        p = re.sub(r"\s+", " ", p).strip()
        if p in seen or not good_para(p, 50) or is_english(p, lang):
            continue
        seen.add(p)
        out.append(p)
    return out


def from_pool(args):
    lang, pool, cap, exclude = args
    f = Path(pool) / lang / "fineweb_docs.parquet"
    if not f.exists():
        return lang, [], {"files": 0}
    pf = pq.ParquetFile(f)
    cols = [c for c in ("id", "url", "text", "date") if c in pf.schema_arrow.names]
    out, st, hosts = [], {"docs": 0, "news_url": 0, "kept": 0}, {}
    for batch in pf.iter_batches(batch_size=8000, columns=cols):
        for r in batch.to_pylist():
            st["docs"] += 1
            url = r.get("url") or ""
            if url in exclude or not is_news(url, lang):
                continue
            st["news_url"] += 1
            h = host_of(url)
            if hosts.get(h, 0) >= max(200, cap // 40):      # no single site dominates the pool
                continue
            ps = paras_of(r.get("text"), lang)
            if len(ps) < 3 or sum(len(p) for p in ps) < 700:
                continue
            hosts[h] = hosts.get(h, 0) + 1
            out.append({"id": r.get("id") or hashlib.sha1(url.encode()).hexdigest()[:16], "url": url, "domain": h,
                        "date": str(r.get("date") or "")[:10], "paras": ps[:18],
                        "chars": sum(len(p) for p in ps[:18]), "src": "fineweb2"})
            st["kept"] += 1
            if len(out) >= cap:
                break
        if len(out) >= cap:
            break
    st["hosts"] = len(hosts)
    return lang, out, st


def from_c4(c4_dir, cap, exclude):
    out, st, hosts = [], {"docs": 0, "kept": 0}, {}
    for f in sorted(glob.glob(str(Path(c4_dir) / "*.json.gz"))):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                st["docs"] += 1
                r = json.loads(line)
                url = r.get("url") or ""
                h = host_of(url)
                if url in exclude or BAD_PATH.search(url) or hosts.get(h, 0) >= max(200, cap // 40):
                    continue
                ps = paras_of(r.get("text"), "en")
                if len(ps) < 3 or sum(len(p) for p in ps) < 700:
                    continue
                hosts[h] = hosts.get(h, 0) + 1
                out.append({"id": hashlib.sha1(url.encode()).hexdigest()[:16], "url": url, "domain": h,
                            "date": str(r.get("timestamp") or "")[:10], "paras": ps[:18],
                            "chars": sum(len(p) for p in ps[:18]), "src": "c4_realnewslike"})
                st["kept"] += 1
                if len(out) >= cap:
                    break
        if len(out) >= cap:
            break
    st["hosts"] = len(hosts)
    return out, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=None)
    ap.add_argument("--c4", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--cap", type=int, default=20000)
    ap.add_argument("--exclude", default="/data/synthdog-doc/evalset/exclude_docs.txt")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    exclude = set(Path(a.exclude).read_text(encoding="utf-8").split()) if Path(a.exclude).exists() else set()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    stats = {}
    langs = a.langs.split(",")
    if a.c4:
        rows, st = from_c4(a.c4, a.cap, exclude)
        with open(Path(a.out) / "en.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats["en"] = st
        langs = [x for x in langs if x != "en"]
    if a.pool and langs:
        with ProcessPoolExecutor(min(a.procs, len(langs))) as ex:
            for lang, rows, st in ex.map(from_pool, [(lg, a.pool, a.cap, exclude) for lg in langs]):
                with open(Path(a.out) / f"{lang}.jsonl", "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                stats[lang] = st
                print(lang, json.dumps(st), flush=True)
    Path(a.out, "_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("RAW_NEWS_DONE", json.dumps({k: v.get("kept") for k, v in stats.items()}), flush=True)


if __name__ == "__main__":
    main()
