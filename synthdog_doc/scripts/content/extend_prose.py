"""Extend the 2M library's book documents (library/<lang>/prose.jsonl) in place, for languages whose rows would run out
before the full run ends (11-30: th ~10 of the 14 waves left, fr about at the last one). New rows come from the same
FinePDFs sample (prose_sample_2m.jsonl) and pass the same exclusions as seed_prose.py, plus every document the library
already uses: its book documents and its seeds (seeds/<lang>.jsonl, seeds/extra/<lang>.jsonl; seed documents and book
documents stay disjoint). Spam documents are dropped, the rest shuffled; n rows are appended with _idx continuing the
file's.

The rolls read the library at a byte cursor (wave_roll.take), so the rows already there keep their offsets. Appending
(rather than replacing the file) lets a JuiceFS client with a cached view of the old file keep reading it as before until
it sees the new size. A marker (<lang>/prose_ext.json) makes a second run refuse instead of appending another batch; the
original file is copied to <lang>/prose.jsonl.orig first.

  python3 extend_prose.py --pool <jfs>/datapool/v1 --lib <jfs>/content_2m/library --add th=3000,fr=2000
"""
import argparse
import json
import random
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_prose import LEGACY_PROSE_ROWS, spam_doc, urls_of  # noqa: E402


def one(args):
    lang, n, a, excl = args
    lib = Path(a.lib) / lang / "prose.jsonl"
    mark = lib.with_name("prose_ext.json")
    if mark.exists():
        return lang, {"error": f"{mark} exists: already extended"}
    bad = set(excl)
    for fn in ("web.jsonl", "wiki.jsonl"):
        bad |= urls_of(Path(a.legacy_corpus) / lang / fn)
    bad |= urls_of(Path(a.local_prose) / f"{lang}.jsonl")
    bad |= urls_of(Path(a.news) / f"{lang}.jsonl")
    for cdir in (x for x in a.earlier.split(",") if x):
        bad |= urls_of(Path(cdir) / "seeds" / f"{lang}.jsonl")
        bad |= urls_of(Path(cdir) / lang / "prose.jsonl")
    with open(Path(a.pool) / lang / "prose_sample.jsonl", encoding="utf-8") as fh:   # the 200k run's window
        for _, line in zip(range(LEGACY_PROSE_ROWS), fh):
            d = json.loads(line)
            bad |= {d.get("doc_id"), d.get("url")}
    for f in (lib, Path(a.lib) / "seeds" / f"{lang}.jsonl", Path(a.lib) / "seeds" / "extra" / f"{lang}.jsonl"):
        bad |= urls_of(f)
    bad -= {None, ""}
    st = {"excluded": 0, "spam": 0}
    rows = []
    for line in open(Path(a.pool) / lang / a.sample, encoding="utf-8"):
        d = json.loads(line)
        if d.get("doc_id") in bad or d.get("url") in bad:
            st["excluded"] += 1
            continue
        if spam_doc(" ".join(p for s in d.get("sections") or [] for p in s.get("paras") or [])):
            st["spam"] += 1
            continue
        rows.append(d)
    st["candidates"] = len(rows)
    random.Random(f"{a.seed}|{lang}").shuffle(rows)
    rows = rows[:n]
    n_old, idx, last = 0, -1, b"\n"
    with open(lib, "rb") as fh:
        for b in fh:
            n_old, last = n_old + 1, b
            idx = max(idx, json.loads(b).get("_idx", -1))
    if not last.endswith(b"\n"):
        return lang, {"error": f"{lib}: the last line has no newline"}
    orig = lib.with_name("prose.jsonl.orig")
    if not orig.exists():
        shutil.copyfile(lib, orig)
    with open(lib, "a", encoding="utf-8") as fh:
        fh.write("".join(json.dumps(dict(d, _idx=idx + 1 + i), ensure_ascii=False) + "\n" for i, d in enumerate(rows)))
    st.update(rows_before=n_old, added=len(rows), first_idx=idx + 1, rows_after=n_old + len(rows))
    mark.write_text(json.dumps(dict(st, sample=a.sample, seed=a.seed), indent=1), encoding="utf-8")
    return lang, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True)
    ap.add_argument("--lib", required=True, help="the library root (<lang>/prose.jsonl, seeds/)")
    ap.add_argument("--add", required=True, help="rows to append per language, e.g. th=3000,fr=2000")
    ap.add_argument("--sample", default="prose_sample_2m.jsonl")
    ap.add_argument("--legacy-corpus", default="/data/synthdog-doc/corpus")
    ap.add_argument("--local-prose", default="/data/synthdog-doc/pool_prose")
    ap.add_argument("--news", default="/data/synthdog-doc/content_v2/news_pool")
    ap.add_argument("--earlier", default="/data/synthdog-doc/content_v2")
    ap.add_argument("--exclude", default="/data/synthdog-doc/evalset/exclude_docs.txt")
    ap.add_argument("--seed", type=int, default=1131)
    a = ap.parse_args()
    excl = set(Path(a.exclude).read_text(encoding="utf-8").split()) if Path(a.exclude).exists() else set()
    add = {k: int(v) for k, v in (x.split("=") for x in a.add.split(","))}
    bad = 0
    with ProcessPoolExecutor(len(add)) as ex:
        for lang, st in ex.map(one, [(lg, n, a, excl) for lg, n in add.items()]):
            print(lang, json.dumps(st), flush=True)
            bad += "error" in st or st["added"] < add[lang]
    print("EXTEND_PROSE_DONE" if not bad else f"EXTEND_PROSE_FAILED {bad}", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
