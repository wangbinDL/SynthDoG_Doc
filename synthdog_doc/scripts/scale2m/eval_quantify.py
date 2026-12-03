"""Measures, on bounded samples, three problems the three-model review of the 2M dataset found (eval_judge.py).

library  book documents: every FinePDFs document the lanes cut from library/<lang>/prose.jsonl (lines before the
         lane's last roll cursor, spam documents skipped as wave_roll.py does) is checked for broken PDF text extraction
           rtl_visual     ar / fa / ur: function words stored reversed (visual order) outnumber their normal form
           presentation   ar / fa / ur: > 5 % of the Arabic-script letters are presentation forms (U+FB50-FEFF)
           mark_first     hi / bn: > 2 % of the words start with a dependent vowel sign (drawn with a dotted circle)
           thai_broken    th: decomposed sara am / doubled sara e (>= 3)
           ko_nospace     ko: < 1 space per 10 Hangul syllables;  ko_jamo: compatibility jamo > 1 % of the syllables
           spaced_cjk     zh / ja / ko: a space between most characters
           wrong_script   non-Latin languages: < 50 % of the letters in the language's script (legacy font encodings)
           garbage        >= 3 of U+FFFD / private-use characters / "(cid:N)" / dotted circles left by the extractor
           mojibake       >= 3 UTF-8-read-as-Latin-1 sequences (Ã©, â€™ ...)
         split_words (Latin-script languages: >= 5 "exam- ple" breaks) is reported apart, not counted as broken.
lines    annotated text lines of sampled pages (one shard per language x type in each given wave, up to --pages pages)
           merged         a line > 1.7x as tall as the median line of its block (>= 3 lines): one annotation spanning
                          several printed lines -- the soft-hyphen case of justified text (merged_hyphen: with a
                          word-internal hyphen in its text)
           invisible      the line's crop has no ink: grey p99 - p1 < 12 (white on white)
           text_overlap   > 30 % of the line's box lies inside another, not nested, text block (text drawn over text)
         by language x type and by imaging branch; example crops go to <out>/ex/
Writes <out>/quantify.json.  Runs on a worker (JFS):
  python3 eval_quantify.py --out <dir> [--waves a07,a16,a25,b07,b16,b25] [--pages 20]
"""
import argparse
import io
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))
from seed_prose import spam_doc  # noqa: E402

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")
RUN = Path("/data/synthdog-doc/scale-2m")
LANES = {"A": "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur".split(","), "B": "ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it".split(",")}
TEXT_CATS = ("text_block", "title", "figure_caption", "table_caption", "header", "footer", "page_footnote",
             "reference", "abstract", "page_number", "table_footnote", "equation_caption")
ARABIC = "\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff"
PRESENTATION = "[\ufb50-\ufdff\ufe70-\ufeff]"
SCRIPT = {"zh-Hans": "\u4e00-\u9fff", "zh-Hant": "\u4e00-\u9fff", "ja": "\u3040-\u30ff\u4e00-\u9fff",
          "ko": "\uac00-\ud7a3", "ru": "\u0400-\u04ff", "ar": ARABIC, "fa": ARABIC, "ur": ARABIC,
          "hi": "\u0900-\u097f", "bn": "\u0980-\u09ff", "th": "\u0e00-\u0e7f"}
LATIN = re.compile("[A-Za-z\u00c0-\u024f]")
REV = {   # function words; a broken right-to-left extraction stores them reversed
    "ar": ["في", "من", "على", "إلى", "أن", "الله", "التي", "الذي"],
    "fa": ["به", "از", "این", "اين", "با", "را", "که", "در"],
    "ur": ["میں", "کے", "کہ", "سے", "ہے", "اور"],
}
MARK = {"hi": "\u093e-\u094c\u0900-\u0903", "bn": "\u09be-\u09cc\u0981-\u0983"}   # dependent vowel signs, signs
GARBAGE = re.compile("\ufffd|[\ue000-\uf8ff]|\\(cid:\\d+\\)|\u25cc")
MOJIBAKE = re.compile("\u00c3[\u0080-\u00bf]|\u00e2\u20ac")
LOW = "a-z\u00e0-\u00f6\u00f8-\u00ff"
SPLIT = re.compile(f"[{LOW}]{{2,}}- (?!und |oder |and |or |et |ou |y |e |o |bis |ve |và |dan |atau )[{LOW}]{{2,}}")
CJK = "\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7a3"
SPACED = re.compile(f"[{CJK}] (?=[{CJK}])")
THAI_BROKEN = ("\u0e4d\u0e32", "\u0e40\u0e40")   # nikhahit + sara aa for sara am; two sara e for sara ae
JAMO = "[\u3131-\u318e]"
BROKEN = ("rtl_visual", "presentation", "mark_first", "thai_broken", "ko_nospace", "ko_jamo", "spaced_cjk",
          "wrong_script", "garbage", "mojibake")


def doc_markers(lang, t):
    """Markers of one document's text (first 300k characters)."""
    t = t[:300000]
    m = {}
    if lang in SCRIPT:
        n_s = len(re.findall(f"[{SCRIPT[lang]}]", t))
        n_l = len(LATIN.findall(t))
        m["wrong_script"] = n_s + n_l >= 200 and n_s / (n_s + n_l) < 0.5
    if lang in REV:
        toks = Counter(re.findall(f"[{ARABIC}]+", t))
        rev = sum(toks[w[::-1]] for w in REV[lang])
        norm = sum(toks[w] for w in REV[lang])
        m["rtl_visual"] = rev >= 3 and rev > norm
        n_a = len(re.findall(f"[{ARABIC}]", t))
        m["presentation"] = n_a >= 200 and len(re.findall(PRESENTATION, t)) > 0.05 * n_a
    if lang in MARK:
        words = len(re.findall(f"[{SCRIPT[lang]}]+", t))
        first = len(re.findall(f"(?:^|\\s)[{MARK[lang]}]", t))
        m["mark_first"] = words >= 50 and first >= 5 and first > 0.02 * words
    if lang == "th":
        m["thai_broken"] = sum(t.count(x) for x in THAI_BROKEN) >= 3
    if lang == "ko":
        h = len(re.findall("[\uac00-\ud7a3]", t))
        m["ko_nospace"] = h >= 200 and t.count(" ") < 0.1 * h
        m["ko_jamo"] = h >= 200 and len(re.findall(JAMO, t)) > max(10, 0.01 * h)
    if lang in ("zh-Hans", "zh-Hant", "ja", "ko"):
        n_c = len(re.findall(f"[{CJK}]", t))
        m["spaced_cjk"] = n_c >= 200 and len(SPACED.findall(t)) > (0.6 if lang == "ko" else 0.3) * n_c
    m["garbage"] = len(GARBAGE.findall(t)) >= 3
    m["mojibake"] = len(MOJIBAKE.findall(t)) >= 3
    if lang not in SCRIPT:
        m["split_words"] = len(SPLIT.findall(t)) >= 5
    return m


def snippet(lang, kind, t):
    """~160 characters around the first occurrence of a marker."""
    pats = {"rtl_visual": "|".join(f"(?<![{ARABIC}]){w[::-1]}(?![{ARABIC}])" for w in REV.get(lang, [])),
            "presentation": PRESENTATION, "mark_first": f"\\s[{MARK.get(lang, 'x')}]",
            "thai_broken": "|".join(THAI_BROKEN), "ko_jamo": JAMO, "spaced_cjk": SPACED.pattern,
            "garbage": GARBAGE.pattern, "mojibake": MOJIBAKE.pattern, "split_words": SPLIT.pattern}
    mm = re.search(pats[kind], t) if pats.get(kind) else None
    i = mm.start() if mm else 0
    return t[max(0, i - 60):i + 100].replace("\n", " ")


def scan_library(job):
    lang, upto = job
    lib = J / "content_2m" / "library" / lang / "prose.jsonl"
    n = spam = chars = 0
    cnt, ex = Counter(), defaultdict(list)
    with open(lib, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= upto:
                break
            d = json.loads(line)
            paras = [x for s in d.get("sections") or [] for x in s.get("paras") or []]
            if spam_doc(" ".join(paras)):      # as wave_roll.py: spam documents were skipped, never printed
                spam += 1
                continue
            t = "\n".join(paras)
            n += 1
            chars += len(t)
            broken = False
            for k, v in doc_markers(lang, t).items():
                if v:
                    cnt[k] += 1
                    broken |= k in BROKEN
                    if len(ex[k]) < 3:
                        ex[k].append({"line": i, "id": d.get("id") or d.get("doc_id") or d.get("url"),
                                      "text": snippet(lang, k, t)})
            cnt["broken"] += broken
    return lang, {"docs": n, "spam_skipped": spam, "lines_scanned": upto, "chars": chars, "counts": dict(cnt),
                  "share": {k: round(v / n, 4) for k, v in cnt.items()} if n else {}, "examples": dict(ex)}


def bbox(poly):
    xs, ys = poly[0::2], poly[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def inside(a, b):
    """Share of box a's area that lies inside box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h) / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def crop_jpeg(rgb, bb, pad=16):
    H, W = rgb.shape[:2]
    x0, y0 = max(0, int(bb[0]) - pad), max(0, int(bb[1]) - pad)
    x1, y1 = min(W, int(bb[2]) + pad), min(H, int(bb[3]) + pad)
    c = Image.fromarray(rgb[y0:y1, x0:x1])
    if max(c.size) > 1400:
        c.thumbnail((1400, 1400))
    buf = io.BytesIO()
    c.save(buf, "JPEG", quality=88)
    return buf.getvalue()


_DROPS = set()


def _set_drops(d):
    global _DROPS
    _DROPS = d


def scan_shard(job):
    """Line checks of up to npages random pages of one shard; one example crop per problem kind and shard."""
    wave, cell, shard, npages, seed = job
    rng = random.Random(f"{seed}|{wave}|{cell}")
    rows = pq.read_table(str(shard), columns=["name", "doc_type", "lang", "branch", "image", "odb"]).to_pylist()
    rows = [r for r in rows if (wave, r["name"]) not in _DROPS]
    rng.shuffle(rows)
    out, shown = [], set()
    for r in rows[:npages]:
        img = Image.open(io.BytesIO(r["image"])).convert("RGB")
        rgb, grey = np.asarray(img), np.asarray(img.convert("L"))
        H, W = grey.shape
        odb = json.loads(r["odb"])
        tblocks = [(bbox(b["poly"]), b) for b in odb.get("layout_dets") or []
                   if b.get("category_type") in TEXT_CATS and b.get("poly")]
        rec = {"wave": wave, "name": r["name"], "type": r["doc_type"], "lang": r["lang"], "branch": r["branch"],
               "lines": 0, "merged": 0, "merged_hyphen": 0, "invisible": 0, "text_overlap": 0, "ex": {}}
        for bi, (bb_blk, b) in enumerate(tblocks):
            lines = [ln for ln in b.get("line_with_spans") or [] if (ln.get("text") or "").strip() and ln.get("poly")]
            boxes = [bbox(ln["poly"]) for ln in lines]
            hs = [bb[3] - bb[1] for bb in boxes]
            med = statistics.median(hs) if len(hs) >= 3 else 0
            others = [ob for oj, (ob, _) in enumerate(tblocks)
                      if oj != bi and inside(ob, bb_blk) < 0.9 and inside(bb_blk, ob) < 0.9]   # nested: no collision
            for ln, bb, h in zip(lines, boxes, hs):
                rec["lines"] += 1
                kinds = []
                if med > 0 and h > 1.7 * med:
                    kinds.append("merged")
                    rec["merged_hyphen"] += bool(re.search(r"\w-\w", ln["text"]))
                x0, y0 = max(0, int(bb[0])), max(0, int(bb[1]))
                x1, y1 = min(W, int(round(bb[2]))), min(H, int(round(bb[3])))
                if x1 - x0 >= 4 and y1 - y0 >= 4:
                    lo, hi = np.percentile(grey[y0:y1, x0:x1], [1, 99])
                    if hi - lo < 12:
                        kinds.append("invisible")
                if any(inside(bb, ob) > 0.3 for ob in others):
                    kinds.append("text_overlap")
                for k in kinds:
                    rec[k] += 1
                    if k not in shown:
                        shown.add(k)
                        rec["ex"][k] = {"text": ln["text"][:300], "jpg": crop_jpeg(rgb, bb), "box_h": round(h, 1),
                                        "block_median_h": round(med, 1)}
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--waves", default="a07,a16,a25,b07,b16,b25")
    ap.add_argument("--pages", type=int, default=20, help="pages per shard (one shard per language x type x wave)")
    ap.add_argument("--seed", type=int, default=1202)
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--root-base", default=None, help="all waves under this root (v2: <J>/scale2m_v2)")
    ap.add_argument("--drops", default=None, help="drop_pages.jsonl: dropped pages are not scanned")
    ap.add_argument("--skip-library", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "ex").mkdir(parents=True, exist_ok=True)
    res = {"waves": a.waves.split(","), "pages_per_shard": a.pages}

    if not a.skip_library:
        jobs = []
        for lane, langs in LANES.items():
            st = json.loads((RUN / f"full{lane}" / "roll_state.json").read_text())
            jobs += [(lg, st["prose_cursor"][lg]["line"]) for lg in langs]
        with ProcessPoolExecutor(len(jobs)) as ex:
            res["library"] = dict(ex.map(scan_library, jobs))
        for lg, v in res["library"].items():
            print(f"LIB {lg} docs {v['docs']} broken {v['share'].get('broken', 0):.3f} "
                  f"{ {k: s for k, s in v['share'].items() if k != 'broken' and s} }", flush=True)

    jobs = []
    for wave in a.waves.split(","):
        root = (Path(a.root_base) / wave if a.root_base else
                J / ("scale2m_fullA" if wave.startswith("a") else "scale2m_fullB") / wave) / "shards"
        by = defaultdict(list)
        for f in sorted(root.glob("*.parquet")):
            t, lg = f.stem.split("__")[:2]
            by[f"{t}__{lg}"].append(f)
        for cell, files in sorted(by.items()):
            jobs.append((wave, cell, random.Random(f"{a.seed}|{wave}|{cell}|shard").choice(files), a.pages, a.seed))
    print(f"shards {len(jobs)}", flush=True)
    pages = []
    drops = set()
    if a.drops:
        drops = {(d["wave"], d["name"]) for d in map(json.loads, open(a.drops, encoding="utf-8"))}
    with ProcessPoolExecutor(a.procs, initializer=_set_drops, initargs=(drops,)) as ex:
        for recs in ex.map(scan_shard, jobs):
            pages += recs
    agg = defaultdict(Counter)
    examples = defaultdict(list)
    for p in pages:
        for key in (f"cell|{p['type']}|{p['lang']}", f"type|{p['type']}", f"lang|{p['lang']}",
                    f"branch|{p['branch']}", "all"):
            c = agg[key]
            c["pages"] += 1
            for k in ("lines", "merged", "merged_hyphen", "invisible", "text_overlap"):
                c[k] += p[k]
                if k in ("merged", "invisible", "text_overlap"):
                    c[f"pages_{k}"] += p[k] > 0
        for k, e in p["ex"].items():
            if sum(x["type"] == p["type"] for x in examples[k]) < 4:
                f = out / "ex" / f"{k}__{p['wave']}__{p['name']}.jpg"
                f.write_bytes(e["jpg"])
                examples[k].append({"wave": p["wave"], "name": p["name"], "type": p["type"], "lang": p["lang"],
                                    "branch": p["branch"], "text": e["text"], "file": str(f), "box_h": e["box_h"],
                                    "block_median_h": e["block_median_h"]})
    res["lines"] = {k: dict(v) for k, v in sorted(agg.items())}
    res["line_examples"] = dict(examples)
    res["pages_scanned"] = len(pages)
    (out / "quantify.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    c = agg["all"]
    print(f"LINES pages {c['pages']} lines {c['lines']} merged {c['merged']} (hyphen {c['merged_hyphen']}, "
          f"{c['pages_merged']} pages) invisible {c['invisible']} ({c['pages_invisible']} pages) text_overlap "
          f"{c['text_overlap']} ({c['pages_text_overlap']} pages)", flush=True)
    for k in sorted(x for x in agg if x.startswith(("type|", "branch|"))):
        c = agg[k]
        print(f"  {k} pages {c['pages']} merged-pages {c['pages_merged']} invisible-pages {c['pages_invisible']} "
              f"overlap-pages {c['pages_text_overlap']}", flush=True)
    print("EVAL_QUANTIFY_DONE", flush=True)


if __name__ == "__main__":
    main()
