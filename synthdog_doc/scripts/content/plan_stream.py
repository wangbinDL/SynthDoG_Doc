"""No-reuse production plan: which content pack / news story goes to which shard (render with generate.py --plan).

Every pack of the content root is assigned to at most one document unit, every news story to at most one shard, so no
body text can be printed twice (stream.py prints each item once inside a document). Units a shard does not reach
within its page budget stay unprinted and are free for a later run; the page metadata (`stream`) is the ledger.

  python3 plan_stream.py --content /data/synthdog-doc/content_v2 --langs hi,ar --pages 111 --chunk-pages 37 \
      --out plan.jsonl [--exclude-ledger prev_ledger.json]
One JSON chunk per line: {"tag","doc_type","lang","seed","pages","units":[...],"stories":[...]} (see stream.py).
"""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

DOC_TYPES = ["paper_single", "paper_double", "exam", "ppt", "report", "textbook", "magazine", "newspaper", "book"]
PACK_KIND = {"paper_single": "paper", "paper_double": "paper", "exam": "exam", "ppt": "ppt", "report": "report",
             "textbook": "lesson", "magazine": "feature", "book": "prose"}
# pages per document (smoke test on the legacy packs; exam from the content_v2 smoke test: 2.8 on finished documents)
# and the hard cap per document
PAGES_PER_DOC = {"paper": 5.0, "exam": 2.8, "ppt": 10.0, "report": 3.5, "lesson": 3.0, "feature": 3.5, "prose": 4.0}
MAX_PAGES = {"paper": 10, "exam": 8, "ppt": 14, "report": 8, "lesson": 6, "feature": 8, "prose": 8}
# magazine: share of stand-alone pages; stories offered per page. A newspaper page prints ~11 stories (smoke test:
# 7-14); stories offered but not printed go back to the chunk pool, so the offer only needs a margin, and the pool is
# split over the chunks in proportion to their demand (scaled down when a language has fewer stories than that).
MAG_PAGES = {"briefs": 0.08, "contents": 0.07, "adpage": 0.05}
STORIES = {"newspaper": 14, "briefs": 6, "contents": 14, "feature_filler": 1}
# document units offered per shard = budget / pages per doc x slack; book documents (free: library text, no LLM) get
# more, since their length varies most by language (2M canary: th / it / zh-Hans book shards ran out of documents at
# 84-95 % of their pages with 1.3)
SLACK_KIND = {"prose": 1.5}


def pid(lang, kind, row):
    body = json.dumps({k: v for k, v in row.items() if not k.startswith("_")}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(f"{lang}|{kind}|{body}".encode("utf-8")).hexdigest()[:12]


def load(content, lang, kind):
    """Packs the renderer will accept (corpus.packs applies the same filters: hedging packs, non-news, short news)."""
    from synthdog_doc import corpus as C
    ok = set(C.pack_index(lang, kind))
    p = Path(content) / lang / f"{kind}.jsonl"
    rows = [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []
    return [{"_idx": r["_idx"], "_pid": r.get("_pid") or pid(lang, kind, r), "fmt": r.get("format"),
             "_roll_n": r.get("_roll_n") or 0} for r in rows if r["_idx"] in ok]


def front_load_carried(lang_chunks):
    """Carried packs (rolled over from earlier waves) into the first document slots of the chunks. A chunk prints its
    first ~60-70 % of units (the rest is the slack); carried packs dealt in pop order filled whole early chunks, tail
    slots included, missed print again and retired (2M run a09: roll-2 papers printed 96 % in the front half of a
    chunk, 7 % in the back half). Slots stay where they are; packs (with their photo-essay flag) are re-dealt: the
    first slot of every chunk, then the second, ... take the carried packs, most-rolled first."""
    by_kind = defaultdict(list)
    for ci, ch in enumerate(lang_chunks):
        for u in ch["units"]:
            if u.get("type") == "doc":
                by_kind[u["pack_kind"]].append((ci, u))
    for slots in by_kind.values():
        packs = [{k: u[k] for k in ("pack_idx", "pack_pid", "_roll", "photoessay") if k in u} for _, u in slots]
        if not any(p.get("_roll") for p in packs):
            continue
        packs.sort(key=lambda p: -(p.get("_roll") or 0))          # stable: the plan's order within a roll count
        seen, ranked = defaultdict(int), []
        for ci, u in slots:
            ranked.append((seen[ci], ci, u))
            seen[ci] += 1
        ranked.sort(key=lambda x: (x[0], x[1]))
        for (_, _, u), p in zip(ranked, packs):
            u.pop("photoessay", None)
            u.update(p)


def photo_counts(lang, kind):
    """Usable large photos per pack, as the renderer sees them (current pack version, file present)."""
    from synthdog_doc import corpus as C
    return {i: len([q for q in r.get("_photos") or [] if (q.get("w") or 0) >= 700])
            for i, r in C.pack_index(lang, kind).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--content", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--types", default=",".join(DOC_TYPES))
    ap.add_argument("--pages", type=int, default=111, help="pages per language x document type")
    ap.add_argument("--chunk-pages", type=int, default=37, help="page budget of one shard")
    ap.add_argument("--slack", type=float, default=1.3, help="document units per shard: budget / pages_per_doc x slack")
    ap.add_argument("--seed", type=int, default=1129)
    ap.add_argument("--exclude-ledger", default=None, help="JSON {lang: {kind: [pids]}, news: {lang: [ids]}} already used")
    ap.add_argument("--pages-by-lang", default=None, help="JSON {lang: pages}: per-language pages (overrides --pages)")
    ap.add_argument("--slack-prose", type=float, default=None, help="document units slack of book shards (default 1.5)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.environ["SDD_CONTENT_DIR"] = a.content
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    used = json.loads(Path(a.exclude_ledger).read_text()) if a.exclude_ledger else {}
    pages_by = json.loads(a.pages_by_lang) if a.pages_by_lang else {}
    if a.slack_prose:
        SLACK_KIND["prose"] = a.slack_prose
    types = a.types.split(",")
    chunks, summary = [], defaultdict(dict)
    for lang in a.langs.split(","):
        rng = random.Random(f"{a.seed}|{lang}")
        free = {}
        for kind in sorted(set(PACK_KIND[t] for t in types if t in PACK_KIND)):   # sorted: same plan in every run
            rows = [r for r in load(a.content, lang, kind) if r["_pid"] not in set(used.get(lang, {}).get(kind, []))]
            rng.shuffle(rows)
            rows.sort(key=lambda r: r["_roll_n"])   # carried items first (popped from the end), else after a second
            free[kind] = rows                        # unprinted wave they retire (2M canary w05: 5-34 % of printed)
        news = [r for r in load(a.content, lang, "news") if r["_pid"] not in set(used.get("news", {}).get(lang, []))]
        rng.shuffle(news)
        news.sort(key=lambda r: -r["_roll_n"])          # carried stories first (dealt from the front)
        ph = photo_counts(lang, "feature")
        # paper packs are shared by the two paper layouts: alternate
        lang_chunks = []
        pages = int(pages_by.get(lang, a.pages))
        n_chunks = max(1, round(pages / a.chunk_pages))
        budgets = [pages // n_chunks + (1 if k < pages % n_chunks else 0) for k in range(n_chunks)]
        for t in types:
            kind = PACK_KIND.get(t)
            for ci, budget in enumerate(budgets):
                tag = f"{t}__{lang}__c{ci:02d}"
                ch = {"tag": tag, "doc_type": t, "lang": lang, "seed": rng.randint(1, 10 ** 9), "pages": budget,
                      "units": []}
                n_story = 0
                if t == "newspaper":
                    ch["units"] = [{"type": "page", "doc_id": f"np{k:03d}"} for k in range(budget)]
                    n_story = budget * STORIES["newspaper"]
                else:
                    n_doc_pages = budget
                    if t == "magazine":
                        page_units = []
                        for role, share in MAG_PAGES.items():
                            k = max(0, round(budget * share + rng.uniform(-0.5, 0.5)))
                            page_units += [{"type": "page", "doc_id": f"{role[:2]}{j:02d}", "role": role}
                                           for j in range(k)]
                            n_story += k * STORIES.get(role, 0)
                        n_doc_pages = budget - len(page_units)
                    n_units = max(1, int(round(n_doc_pages / PAGES_PER_DOC[kind] * SLACK_KIND.get(kind, a.slack))))
                    units = []
                    for k in range(n_units):
                        if not free[kind]:
                            break
                        r = free[kind].pop()
                        u = {"type": "doc", "doc_id": f"d{k:03d}", "pack_kind": kind, "pack_idx": r["_idx"],
                             "pack_pid": r["_pid"], "max_pages": MAX_PAGES[kind], "_roll": r["_roll_n"]}
                        if t == "magazine":
                            u["photoessay"] = r["fmt"] != "interview" and ph.get(r["_idx"], 0) >= 2 and rng.random() < 0.3
                            n_story += STORIES["feature_filler"] * 2
                        if t == "book":
                            u["imprint"] = rng.random() < 0.08
                            u["toc"] = rng.random() < 0.12
                        units.append(u)
                    if t == "magazine":
                        # stand-alone pages between the features
                        for pu in page_units:
                            units.insert(rng.randint(0, len(units)), pu)
                    ch["units"] = units
                ch["_demand"] = n_story
                lang_chunks.append(ch)
        front_load_carried(lang_chunks)
        # deal the language's stories: demand-proportional, scaled down if short
        demand = sum(c["_demand"] for c in lang_chunks)
        scale = min(1.0, len(news) / demand) if demand else 0.0
        for ch in lang_chunks:
            n_story = int(ch.pop("_demand") * scale)
            if n_story:
                take, news = news[:n_story], news[n_story:]
                ch["stories"] = [r["_idx"] for r in take]
            chunks.append(ch)
            s = summary[lang].setdefault(ch["doc_type"], {"chunks": 0, "pages": 0, "doc_units": 0, "stories": 0})
            s["chunks"] += 1
            s["pages"] += ch["pages"]
            s["doc_units"] += sum(1 for u in ch["units"] if u["type"] == "doc")
            s["stories"] += len(ch.get("stories") or [])
        summary[lang]["_left"] = {k: len(v) for k, v in free.items()}
        summary[lang]["_left"]["news"] = len(news)
        summary[lang]["_news_demand"] = demand
        summary[lang]["_news_scale"] = round(scale, 3)
    # interleave languages and types so every shard of a worker part mixes content
    random.Random(a.seed).shuffle(chunks)
    with open(a.out, "w", encoding="utf-8") as fh:
        for c in chunks:
            for u in c["units"]:
                u.pop("_roll", None)
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    short = {lg: dict(s["_left"], news_scale=s["_news_scale"]) for lg, s in summary.items()}
    print(f"chunks={len(chunks)} pages={sum(c['pages'] for c in chunks)} left={json.dumps(short)}", file=sys.stderr)


if __name__ == "__main__":
    main()
