"""LLM news editing for the no-reuse library: real articles of the deduplicated news pool (dedup_news.py) become article
packages (edited headline, deck, kicker, brief, pull quote; boilerplate paragraphs dropped). The body text stays
verbatim. Several articles per request (same instructions, shared overhead); every answer is checked against its own
article and articles with a missing / inconsistent answer are redone one by one.

  python3 news_edit.py --pool /data/synthdog-doc/content_v2/news_pool --out /data/synthdog-doc/content_v2 \
      --langs hi,ar --n 2000 --batch 8 --cap 48
Output: <out>/<lang>/news.jsonl (schema of content/<lang>/news.jsonl; _idx = line number in the pool file).
Model: GPT-6.1-Sol as the mid key's route pool (llm.POOLS["sol"]); --cap is the requests in flight per route in this
process (192 per route over all processes). A plain model id (e.g. the paygo id) is paced with --rps instead.
Raising --n later adds the next articles in priority order (resumable).
"""
import argparse
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthdog_doc import llm  # noqa: E402
from synthdog_doc.langs import LANGS  # noqa: E402

from raw_news import host_of  # noqa: E402

DATED = re.compile(r"/(19|20)\d\d[/-][01]?\d")

PROMPT = """You are a copy editor at a {lname}-language newspaper in {countries}. Below are {k} raw articles scraped from
news websites. Paragraphs are numbered within each article. Some paragraphs may be boilerplate (ads, navigation,
"read more", cookie notices, related links, social buttons, duplicated lines).

{articles}

For EACH article return one JSON object (all text in {lname}, written as a professional {lname} newspaper would print it):
{{"id": the article id,
 "is_news": true/false (false if it is not a genuine news/feature article, e.g. a product page, ad, forum, listing),
 "section": one of ["National","International","Economy","Sports","Culture","Politics","Science","Health",
   "Technology","Education","Local","Opinion","Entertainment","Business","World"],
 "kicker": "short section/topic label (1-3 words)",
 "headline": "edited headline for THIS article, 5-14 words, no site name, no trailing period",
 "subhead": "optional second headline line (or empty)",
 "deck": "one-sentence standfirst summarizing THIS article",
 "dateline": "city of the story if stated, else empty",
 "keep": [indices of paragraphs that are genuine article body, in order; drop boilerplate/duplicates],
 "photo_topic": one of ["people","crowd","politics","sports","business","industry","health","science",
   "technology","nature","city","building","transport","food","education","culture","agriculture","weather",
   "military","religion"],
 "pull_quote": "a short striking sentence copied verbatim from the kept paragraphs (or empty)",
 "brief": "1-2 sentence summary for a news-in-brief column"}}
Return ONLY a JSON array with exactly {k} objects, one per article, in the order given."""

_lock = threading.Lock()


def fmt_article(i, art):
    paras = "\n".join(f"[{k}] {p[:600]}" for k, p in enumerate(art["paras"]))
    return f"=== ARTICLE id={i} (site: {art.get('domain', '')}) ===\n{paras}"


def check(ans, art):
    """Answer belongs to this article: valid paragraph indices, a headline, a verbatim pull quote (if any)."""
    if not isinstance(ans, dict) or not str(ans.get("headline") or "").strip():
        return False
    keep = [k for k in ans.get("keep") or [] if isinstance(k, int) and 0 <= k < len(art["paras"])]
    if ans.get("keep") and not keep:
        return False
    pq = str(ans.get("pull_quote") or "").strip()
    if pq and not any(pq[:40] in p for p in art["paras"]):
        ans["pull_quote"] = ""              # paraphrased quote: drop it, keep the rest
    return True


def record(lang, i, art, ans, meta, k):
    keep = [x for x in ans.get("keep") or [] if isinstance(x, int) and 0 <= x < len(art["paras"])]
    obj = {key: ans.get(key, "") for key in ("is_news", "section", "kicker", "headline", "subhead", "deck", "dateline",
                                             "photo_topic", "pull_quote", "brief")}
    obj["is_news"] = ans.get("is_news", True) is not False
    obj["body"] = [art["paras"][x] for x in keep] if keep else art["paras"]
    obj.update({"_idx": i, "_lang": lang, "_model": meta.get("model"), "_route": meta.get("route"),
                "_usage": meta.get("usage"), "_batch": k,
                "_pool_id": art.get("id"), "url": art.get("url"), "domain": art.get("domain"), "date": art.get("date"),
                "source_kind": "news", "src": art.get("src"), "orig_title": ""})
    return obj


def call_patient(model, prompt, **kw):
    """llm.call, but the gateway's per-account concurrency cap (shared with other jobs) is waited out, not failed."""
    for attempt in range(12):
        try:
            return llm.call(model, prompt, **kw)
        except RuntimeError as e:
            if "Concurrency limit" not in str(e) or attempt == 11:
                raise
            time.sleep(30 + random.random() * 60)


def priority(lang, art):
    """Articles of the language's news sites first (LLM marks ~97 % as news), then dated article URLs under the
    country TLDs (~72 %), then the rest (~66 %)."""
    h = host_of(art.get("url") or "")
    if any(h == d or h.endswith("." + d) for d in LANGS[lang].news_domains):
        return 0
    return 1 if DATED.search(art.get("url") or "") else 2


def work(lang, group, model, effort, key, out_path):
    L = LANGS[lang]
    prompt = PROMPT.format(lname=L.name, countries=", ".join(L.countries), k=len(group),
                           articles="\n\n".join(fmt_article(i, a) for i, a in group))
    text, meta = call_patient(model, prompt, max_tokens=4000 + 1500 * len(group), effort=effort, timeout=900, key=key)
    obj = llm.extract_json(text)
    answers = obj if isinstance(obj, list) else (obj.get("articles") or obj.get("items") or [obj])
    by_id = {}
    for a in answers:
        if isinstance(a, dict):
            try:
                by_id[int(a.get("id"))] = a
            except (TypeError, ValueError):
                pass
    done, missing = [], []
    for i, art in group:
        a = by_id.get(i)
        if a is not None and check(a, art):
            done.append(record(lang, i, art, a, meta, len(group)))
        else:
            missing.append((i, art))
    with _lock:
        with open(out_path, "a", encoding="utf-8") as f:
            for o in done:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
    return len(done), missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--n", type=int, default=2100, help="articles per language (first n of the pool order)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0, help="threads (default: --cap x routes for a pool, else 8)")
    ap.add_argument("--cap", type=int, default=48, help="requests in flight per route of the pool in this process")
    ap.add_argument("--n-lang", default="", help="per-language overrides of --n, e.g. zh-Hans=3000,ja=2600")
    ap.add_argument("--model", default="pool:sol")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--key", default="mid")
    ap.add_argument("--rps", type=float, default=4.0, help="request pacing of a plain model id (not a pool)")
    a = ap.parse_args()
    if a.model.startswith("pool:"):
        llm.set_pool_cap(a.model[5:], a.cap)
        a.workers = a.workers or a.cap * len(llm.POOLS[a.model[5:]])
    else:
        llm.set_rate(a.model, a.rps)
        a.workers = a.workers or 8
    n_lang = {k: int(v) for k, v in (x.split("=") for x in a.n_lang.split(",") if x)}
    jobs = []
    for lang in a.langs.split(","):
        out = Path(a.out) / lang / "news.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        done = set()
        for x in open(out, encoding="utf-8") if out.exists() else ():
            try:                              # a line cut by a killed writer is skipped (that article is redone)
                done.add(json.loads(x)["_idx"])
            except ValueError:
                pass
        arts = [json.loads(x) for x in open(Path(a.pool) / f"{lang}.jsonl", encoding="utf-8")]
        chosen = sorted(range(len(arts)), key=lambda i: (priority(lang, arts[i]), i))[: n_lang.get(lang, a.n)]
        todo = [(i, arts[i]) for i in sorted(chosen) if i not in done]
        for b in range(0, len(todo), a.batch):
            jobs.append((lang, todo[b:b + a.batch], out))
    jobs.sort(key=lambda j: (j[1][0][0], j[0]))           # round-robin over languages
    print("batches", len(jobs), "articles", sum(len(j[1]) for j in jobs), flush=True)
    ok = fail = 0
    t0 = time.time()
    retry = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(work, lang, g, a.model, a.effort, a.key, out): (lang, g, out) for lang, g, out in jobs}
        for f in as_completed(futs):
            lang, g, out = futs[f]
            try:
                n, missing = f.result()
                ok += n
                retry += [(lang, [m], out) for m in missing]
            except Exception as e:  # noqa: BLE001
                fail += len(g)
                retry += [(lang, [m], out) for m in g]
                print("FAIL", lang, [i for i, _ in g], repr(e)[:200], flush=True)
            if (ok + fail) % 200 < a.batch:
                print(f"progress ok={ok} fail={fail} retry={len(retry)} {time.time() - t0:.0f}s", flush=True)
        # second pass: one article per request
        futs = {ex.submit(work, lang, g, a.model, a.effort, a.key, out): (lang, g) for lang, g, out in retry}
        ok2 = 0
        for f in as_completed(futs):
            try:
                n, missing = f.result()
                ok2 += n
            except Exception as e:  # noqa: BLE001
                print("FAIL2", futs[f][0], futs[f][1][0][0], repr(e)[:200], flush=True)
    print(f"NEWS_EDIT_DONE ok={ok} retried_ok={ok2} of_retry={len(retry)} sec={time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
