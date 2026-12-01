"""Content dirs of the books-only waves of the 2M v2 run (step 5): a26 (lane A languages) and b26 (lane B languages).
Each language's book documents are the replacement library (web_book_library.py, <J>/content_2m/library_web); the
pages to plan per language = the language's v1 book pages dropped as garbled (book_drop_list.py stats) x --margin.

  python3 book_wave_prep.py --drops <dir>/book_drop_stats.json [--margin 1.05] [--waves a26,b26] [--langs ar,zh-Hans]
Writes <J>/content_2m/<W>/<lang>/prose.jsonl and <W>/_pages_by_lang.json (passed to wave_plan.sh as PAGES_BY_LANG).
"""
import argparse
import json
import shutil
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
    a = ap.parse_args()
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
            n = sum(1 for _ in open(src, encoding="utf-8"))
            (root / lg).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, root / lg / "prose.jsonl")
            pages[lg] = a.pages or int(round(drops[lg]["dropped"] * a.margin))
            print(f"PREP {w} {lg} library docs {n} pages {pages[lg]}", flush=True)
        (root / "_pages_by_lang.json").write_text(json.dumps(pages), encoding="utf-8")
        (root / "_langs.txt").write_text(",".join(langs), encoding="utf-8")
    print("BOOK_WAVE_PREP_DONE", flush=True)


if __name__ == "__main__":
    main()
