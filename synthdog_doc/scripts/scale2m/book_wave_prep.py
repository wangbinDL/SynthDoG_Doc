"""Content dirs of the books-only waves of the 2M v2 run (step 5): a26 (lane A languages) and b26 (lane B languages).
Each language's book documents are the replacement library (web_book_library.py, <J>/content_2m/library_web); the
pages to plan per language = the language's v1 book pages dropped as garbled (book_drop_list.py stats) x --margin.

  python3 book_wave_prep.py --drops <dir>/book_drop_stats.json [--margin 1.05] [--waves a26,b26] [--langs ar,zh-Hans]
Writes <J>/content_2m/<W>/<lang>/prose.jsonl and <W>/_pages_by_lang.json (passed to wave_plan.sh as PAGES_BY_LANG).
"""
import argparse
import json
from pathlib import Path

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")
LANES = {"a26": "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur".split(","), "b26": "ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it".split(",")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drops", required=True)
    ap.add_argument("--margin", type=float, default=1.05)
    ap.add_argument("--waves", default="a26,b26")
    ap.add_argument("--langs", default="", help="only these languages (canary)")
    ap.add_argument("--pages", type=int, default=0, help="fixed pages per language instead of the drop counts (canary)")
    ap.add_argument("--lib", default=str(J / "content_2m" / "library_web"))
    ap.add_argument("--pages-by-lang", default=None, help="JSON {lang: pages}: instead of the drop counts")
    ap.add_argument("--exclude-printed", default=None,
                    help="<printed ledger json>:<wave> or shards:<wave>, comma separated: leave out the library rows "
                         "those waves printed (top-up waves; shards: read from <J>/scale2m_v2/<wave>/shards)")
    ap.add_argument("--ledger-out", default=None, help="<in ledger>:<out ledger>: add the shards:<wave> prints to it")
    a = ap.parse_args()
    fixed = json.loads(a.pages_by_lang) if a.pages_by_lang else {}
    printed_idx, shard_packs = {}, {}
    for spec in (x for x in (a.exclude_printed or "").split(",") if x):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))
        from plan_stream import pid
        src, pw = spec.rsplit(":", 1)
        if src == "shards":
            import pyarrow.parquet as pq
            packs = {}
            for f in (J / "scale2m_v2" / pw / "shards").glob("*.parquet"):
                for r in pq.read_table(str(f), columns=["lang", "meta"]).to_pylist():
                    pk = (json.loads(r["meta"]).get("stream") or {}).get("pack")
                    if pk:
                        packs.setdefault(r["lang"], set()).add(pk)
            shard_packs[pw] = {lg: sorted(v) for lg, v in packs.items()}
        else:
            packs = json.loads(Path(src).read_text())[pw]["packs"]
        for lg, pids in packs.items():
            pids = set(pids)
            printed_idx.setdefault(lg, set()).update(
                d["_idx"] for d in map(json.loads, open(J / "content_2m" / pw / lg / "prose.jsonl", encoding="utf-8"))
                if pid(lg, "prose", d) in pids)
    if a.ledger_out:
        li, lo = a.ledger_out.split(":")
        led = json.loads(Path(li).read_text())
        for pw, packs in shard_packs.items():
            led[pw] = {"packs": packs, "stories": {}}
        Path(lo).write_text(json.dumps(led))
        print(f"LEDGER {lo} waves {sorted(led)[-3:]}", flush=True)
    drops = json.loads(Path(a.drops).read_text())
    only = {x for x in a.langs.split(",") if x}
    for w in a.waves.split(","):
        langs = [lg for lg in LANES[w[:1] + "26"] if not only or lg in only]
        root = J / "content_2m" / w
        if (root / "_plan.jsonl").exists():
            raise SystemExit(f"{root}/_plan.jsonl exists: refusing to rebuild a planned wave")
        pages = {}
        for lg in langs:
            src = Path(a.lib) / lg / "prose.jsonl"
            (root / lg).mkdir(parents=True, exist_ok=True)
            skip = printed_idx.get(lg, set())
            n = 0
            with open(src, encoding="utf-8") as fi, open(root / lg / "prose.jsonl", "w", encoding="utf-8") as fo:
                for line in fi:
                    if json.loads(line)["_idx"] in skip:
                        continue
                    fo.write(line)
                    n += 1
            pages[lg] = int(fixed[lg]) if lg in fixed else a.pages or int(round(drops[lg]["dropped"] * a.margin))
            if skip:
                print(f"PREP {w} {lg} left out {len(skip)} rows printed by {a.exclude_printed}", flush=True)
            print(f"PREP {w} {lg} library docs {n} pages {pages[lg]}", flush=True)
        (root / "_pages_by_lang.json").write_text(json.dumps(pages), encoding="utf-8")
        (root / "_langs.txt").write_text(",".join(langs), encoding="utf-8")
    print("BOOK_WAVE_PREP_DONE", flush=True)


if __name__ == "__main__":
    main()
