"""Completeness check of a wave's LLM generation (wave_gen.sh), after phase 1 or phase 2.

A rolled wave (wave_roll.py) starts with every file pre-filled by carried rows, so "file non-empty" proves nothing:
the check counts what this wave's own jobs produced.
  phase 1: packs with _idx in the wave's job index range (_ranges.json), per language x kind; news stories edited from
           the wave's cut news pool (_idx below ROLL_BASE) vs the pool's lines
  phase 2: enrichment rows for paper / report packs, photo rows for news / feature / lesson / ppt items (an empty photo
           list counts: no fitting photo was found), each matching the pack version
A wave without _ranges.json (rehearsal layout) only needs non-empty files.

  python3 gen_check.py --content <c>/w04 --phase 1
exit 0 = complete, 1 = short (per language x kind below MIN_ONE, or a kind below MIN_ALL), prints one JSON line.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROLL_BASE = 10_000_000
MIN_ONE, MIN_ALL = 0.9, 0.97      # per language x kind (when >= 5 were asked for) / per kind over all languages
KINDS = ["paper", "exam", "ppt", "report", "lesson", "feature"]
X_SIDE = {"paper": "paper_x", "report": "report_x"}
PHOTO_SIDE = {"ppt": "ppt_photos", "lesson": "lesson_photos", "feature": "feature_photos", "news": "news_photos"}
LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it"


def rows(path):
    out = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for x in f:
                try:
                    out.append(json.loads(x))
                except ValueError:
                    pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--content", required=True)
    ap.add_argument("--phase", required=True, choices=["1", "2"])
    ap.add_argument("--langs", default=LANGS)
    a = ap.parse_args()
    c = Path(a.content)
    langs = a.langs.split(",")
    if not (c / "_ranges.json").exists():
        kinds = KINDS + ["news"] if a.phase == "1" else list(X_SIDE.values()) + list(PHOTO_SIDE.values())
        miss = [f"{lg}/{k}" for lg in langs for k in kinds
                if not (c / lg / f"{k}.jsonl").exists() or (c / lg / f"{k}.jsonl").stat().st_size == 0]
        print(json.dumps({"phase": a.phase, "layout": "plain", "ok": not miss, "missing": miss[:12]}), flush=True)
        sys.exit(1 if miss else 0)
    ranges = json.loads((c / "_ranges.json").read_text())
    want, got, short = Counter(), Counter(), {}

    def count(lang, kind, n_want, n_got):
        want[kind] += n_want
        got[kind] += n_got
        if n_want >= 5 and n_got < MIN_ONE * n_want:
            short[f"{lang}/{kind}"] = [n_got, n_want]

    for lang in langs:
        if a.phase == "1":
            for kind in KINDS:
                lo, hi = (ranges.get(lang) or {}).get(kind) or [0, 0]
                idx = {r.get("_idx") for r in rows(c / lang / f"{kind}.jsonl")}
                count(lang, kind, hi - lo, sum(1 for i in idx if isinstance(i, int) and lo <= i < hi))
            pool = sum(1 for _ in open(c / "news_pool" / f"{lang}.jsonl", encoding="utf-8")) \
                if (c / "news_pool" / f"{lang}.jsonl").exists() else 0
            idx = {r.get("_idx") for r in rows(c / lang / "news.jsonl")}
            count(lang, "news", pool, sum(1 for i in idx if isinstance(i, int) and i < ROLL_BASE))
        else:
            for kind, side in list(X_SIDE.items()) + list(PHOTO_SIDE.items()):
                items = [r for r in rows(c / lang / f"{kind}.jsonl") if kind != "news" or r.get("is_news", True)]
                pids = {r.get("_idx"): r.get("_pid") for r in items}
                have = {d.get("_idx") for d in rows(c / lang / f"{side}.jsonl")
                        if not d.get("_pid") or d.get("_pid") == pids.get(d.get("_idx"))}
                count(lang, side, len(items), sum(1 for i in pids if i in have))
    low = {k: round(got[k] / want[k], 4) for k in want if want[k] and got[k] < MIN_ALL * want[k]}
    ok = not short and not low
    print(json.dumps({"phase": a.phase, "ok": ok, "produced": {k: [got[k], want[k]] for k in want},
                      "kinds_below_min": low, "short": dict(list(short.items())[:20]), "n_short": len(short)}),
          flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
