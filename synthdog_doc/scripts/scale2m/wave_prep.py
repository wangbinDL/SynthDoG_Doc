"""Cut one wave of the 2M library out of the shared pools (JFS), so every wave is a self-contained content root
(the layout of content_v2) and waves never share a book document or a news article.

  python3 wave_prep.py --root <jfs>/content_2m --wave w01 --prose 0:60 --news 0:2600
writes <root>/<wave>/<lang>/prose.jsonl (book documents [a, b) of library/<lang>/prose.jsonl, their _idx kept) and
<root>/<wave>/news_pool/<lang>.jsonl (articles [a, b) of news_pool/<lang>.jsonl, input of news_edit.py). Packs are
generated into the wave by gen_packs.py --first (job index ranges), with the shared seeds of library/seeds.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))
from seed_prose import spam_doc  # noqa: E402   (book documents: counterfeit / casino SEO pages are never cut into a wave)

LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it"


def cut(src, dst, a, b, skip=None):
    """Rows [a, b) of src into dst; rows for which skip(row) is true are left out (counted apart)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    n = dropped = 0
    with open(src, encoding="utf-8") as fi, open(dst, "w", encoding="utf-8") as fo:
        for k, line in enumerate(fi):
            if k >= b:
                break
            if k >= a:
                if skip and skip(json.loads(line)):
                    dropped += 1
                    continue
                fo.write(line)
                n += 1
    return n if skip is None else (n, dropped)


def prose_spam(d):
    return spam_doc(" ".join(p for sct in d.get("sections") or [] for p in sct.get("paras") or []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--wave", required=True)
    ap.add_argument("--prose", required=True, help="a:b, book documents of the library")
    ap.add_argument("--news", required=True, help="a:b, articles of the deduplicated news pool")
    ap.add_argument("--langs", default=LANGS)
    a = ap.parse_args()
    root, w = Path(a.root), Path(a.root) / a.wave
    pa, pb = (int(x) for x in a.prose.split(":"))
    na, nb = (int(x) for x in a.news.split(":"))
    stats = {}
    for lang in a.langs.split(","):
        n_prose, n_spam = cut(root / "library" / lang / "prose.jsonl", w / lang / "prose.jsonl", pa, pb, prose_spam)
        stats[lang] = {"prose": n_prose, "prose_spam_skipped": n_spam,
                       "news": cut(root / "news_pool" / f"{lang}.jsonl", w / "news_pool" / f"{lang}.jsonl", na, nb)}
    (w / "_wave.json").write_text(json.dumps({"prose": a.prose, "news": a.news, "counts": stats}, indent=1))
    print("WAVE_PREP", a.wave, json.dumps(stats))


if __name__ == "__main__":
    main()
