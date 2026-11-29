"""Clean news pool for the no-reuse library: near-duplicate removal (syndicated copies across sites), exclusion of the
evaluation material (real eval-set URLs, legacy news packs used by the synthetic eval set and their near copies), and a
bounded per-language subset for LLM editing.

  python3 dedup_news.py --raw /data/.../raw/news --legacy /data/synthdog-doc/content --out /data/.../news_pool \
      --keep 6000 --langs hi,ar,...
Output: <out>/<lang>.jsonl (articles kept, in a random order) + <out>/_dedup_stats.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthdog_doc.neardup import LSH, MinHasher, jaccard_est  # noqa: E402


def body_text(paras, n=4, cap=1500):
    return " ".join(paras[:n])[:cap]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--legacy", default="/data/synthdog-doc/content")
    ap.add_argument("--exclude", default="/data/synthdog-doc/evalset/exclude_docs.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=int, default=6000)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--thr", type=float, default=0.6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    excl = set(Path(a.exclude).read_text(encoding="utf-8").split()) if Path(a.exclude).exists() else set()
    mh = MinHasher(64)
    stats = {}
    for lang in a.langs.split(","):
        rows = [json.loads(x) for x in open(Path(a.raw) / f"{lang}.jsonl", encoding="utf-8") if x.strip()]
        random.Random(f"news|{lang}").shuffle(rows)
        lsh = LSH(16)
        sigs = {}
        st = {"raw": len(rows), "eval_url": 0, "legacy_near": 0, "near_dup": 0, "kept": 0}
        # legacy news (used by the synthetic eval set and the 200k run): never reprinted, nor their near copies
        legacy = Path(a.legacy) / lang / "news.jsonl"
        leg_urls = set()
        if legacy.exists():
            for x in open(legacy, encoding="utf-8"):
                d = json.loads(x)
                leg_urls.add(d.get("url") or "")
                s = mh.signature(body_text(d.get("body") or []))
                key = f"legacy:{len(sigs)}"
                sigs[key] = s
                lsh.add(key, s)
        kept = []
        for r in rows:
            if r["url"] in excl or r["url"] in leg_urls:
                st["eval_url"] += 1
                continue
            s = mh.signature(body_text(r["paras"]))
            hit = None
            for c in lsh.query(s):
                if jaccard_est(s, sigs[c]) >= a.thr:
                    hit = c
                    break
            if hit is not None:
                st["legacy_near" if hit.startswith("legacy:") else "near_dup"] += 1
                continue
            key = r["id"]
            sigs[key] = s
            lsh.add(key, s)
            kept.append(r)
            if len(kept) >= a.keep:
                break
        with open(out / f"{lang}.jsonl", "w", encoding="utf-8") as fh:
            for r in kept:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        st["kept"] = len(kept)
        st["scanned"] = st["eval_url"] + st["legacy_near"] + st["near_dup"] + st["kept"]
        stats[lang] = st
        print(lang, json.dumps(st), flush=True)
    (out / "_dedup_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
