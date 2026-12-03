"""Share of garbled book documents per language, judged by an LLM on the text itself (the marker scan of
eval_quantify.py only sees specific artifacts: the three-model review also found bad-OCR word salad in Urdu / Persian,
dropped Thai tone marks and spurious spaces inside Korean words).

For each language: N documents drawn at random from the library lines the run cut (before the lane's final cursor,
spam skipped as wave_roll.py does), a ~2,500-character window of each (from a random paragraph), classified by
GPT-6.1 Sol (mid key route pool) as clean / minor / garbled with the damage kinds and quoted evidence; the marker scan
runs on the same window for comparison. Writes <out>/bookcheck.jsonl (one line per document, resumable) and
<out>/bookcheck.json (shares with Wilson 95 % intervals). Runs on a worker (JFS):
  python3 eval_bookcheck.py --out <dir> [--n 40]
"""
import argparse
import json
import math
import random
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from seed_prose import spam_doc  # noqa: E402
from synthdog_doc import llm  # noqa: E402
from synthdog_doc.judge import LNAME  # noqa: E402
from eval_quantify import BROKEN, J, LANES, RUN, doc_markers  # noqa: E402

PROMPT = """You check the source text of book documents that are typeset into synthetic {lname} book pages for OCR
training: the printed page shows exactly this text and the ground truth is this text. The text was extracted from PDFs
(some of them scanned, i.e. OCR). Judge only whether this is text a correctly printed {lname} book would contain.
The excerpt is a window of consecutive paragraphs: it may start or end in the middle of a sentence, that is not damage.

verdict:
- "clean": normal {lname} text (rare typos are fine; old spelling, technical terms and foreign words are fine)
- "minor": a few isolated extraction artifacts (one broken word, a stray symbol), otherwise correct
- "garbled": systematic damage that would teach an OCR model wrong text, e.g. missing / misplaced diacritics, vowel
  signs or tone marks; letters swapped or dropped inside ligatures; words run together without spaces or spaces
  inside words; non-words or word salad from bad OCR; reversed character or word order; mojibake; wrong script

Return ONLY a JSON object: {{"verdict": "clean" | "minor" | "garbled", "damage": ["short label", ...],
"evidence": "up to 3 short quotes from the text with what they should be"}}

TEXT:
<<<
{text}
>>>"""

_lock = threading.Lock()


def window(paras, rng, size=2500):
    """~size characters of consecutive paragraphs from a random start (a whole document if it is shorter)."""
    total = sum(len(p) + 1 for p in paras)
    if total <= size:
        return "\n".join(paras)
    starts = [i for i in range(len(paras)) if sum(len(p) + 1 for p in paras[i:]) >= size] or [0]
    i = rng.choice(starts)
    out, n = [], 0
    for p in paras[i:]:
        out.append(p)
        n += len(p) + 1
        if n >= size:
            break
    return "\n".join(out)[:size + 500]


WAVE_CONTENT = {}   # --waves (v2): lang -> (content dir of the books-only wave, planned library _idx)


def sample_docs(lang, upto, n, seed):
    rng = random.Random(f"{seed}|{lang}")
    keep = []
    src = J / "content_2m" / "library" / lang / "prose.jsonl"
    planned = None
    if lang in WAVE_CONTENT:
        src, planned = WAVE_CONTENT[lang][0] / lang / "prose.jsonl", WAVE_CONTENT[lang][1]
    with open(src, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if planned is None and i >= upto:
                break
            d = json.loads(line)
            if planned is not None and d.get("_idx") not in planned:
                continue
            paras = [x for s in d.get("sections") or [] for x in s.get("paras") or []]
            if paras and not spam_doc(" ".join(paras)):
                keep.append((i, paras))
    pick = rng.sample(keep, min(n, len(keep)))
    return [(lang, i, window(paras, rng)) for i, paras in pick]


def check(job, out):
    lang, line, text = job
    obj = None
    for _ in range(3):
        try:
            raw, meta = llm.call("pool:sol", PROMPT.format(lname=LNAME[lang], text=text), max_tokens=4000,
                                 effort="low", key="mid", json_mode=True, timeout=300)
            obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
            if obj.get("verdict") in ("clean", "minor", "garbled"):
                break
        except Exception as e:  # noqa: BLE001
            obj = {"verdict": "error", "evidence": repr(e)[:200]}
    m = doc_markers(lang, text)
    rec = {"lang": lang, "line": line, "verdict": obj.get("verdict"), "damage": obj.get("damage"),
           "evidence": obj.get("evidence"), "markers": [k for k, v in m.items() if v and k in BROKEN],
           "text": text[:600]}
    with _lock, open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def wilson(k, n, z=1.96):
    if not n:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1203)
    ap.add_argument("--threads", type=int, default=96)
    ap.add_argument("--waves", default="", help="v2: books-only waves (a26,b26): sample the documents their plans offer")
    a = ap.parse_args()
    for w in (x for x in a.waves.split(",") if x):
        c = J / "content_2m" / w
        idx = {}
        for x in open(c / "_plan.jsonl", encoding="utf-8"):
            ch = json.loads(x)
            idx.setdefault(ch["lang"], set()).update(u["pack_idx"] for u in ch.get("units") or [] if u.get("pack_kind") == "prose")
        for lg, s_ in idx.items():
            WAVE_CONTENT[lg] = (c, s_)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jl = out / "bookcheck.jsonl"
    done = set()
    if jl.exists():
        for x in open(jl, encoding="utf-8"):
            r = json.loads(x)
            if r.get("verdict") != "error":
                done.add((r["lang"], r["line"]))
    cur = {}
    for lane, langs in LANES.items():
        st = json.loads((RUN / f"full{lane}" / "roll_state.json").read_text())
        cur.update({lg: st["prose_cursor"][lg]["line"] for lg in langs})
    with ThreadPoolExecutor(len(cur)) as ex:
        jobs = [j for js in ex.map(lambda lg: sample_docs(lg, cur[lg], a.n, a.seed), cur) for j in js]
    todo = [j for j in jobs if (j[0], j[1]) not in done]
    print(f"documents {len(jobs)}, to check {len(todo)}", flush=True)
    llm.set_pool_cap("sol", max(8, a.threads // 4))
    with ThreadPoolExecutor(a.threads) as ex:
        for k, _ in enumerate(ex.map(lambda j: check(j, jl), todo), 1):
            if k % 100 == 0:
                print(f"checked {k}", flush=True)
    recs = {}
    for x in open(jl, encoding="utf-8"):
        r = json.loads(x)
        recs[(r["lang"], r["line"])] = r            # the last answer of a document wins (reruns after errors)
    by = defaultdict(Counter)
    marker_x = defaultdict(Counter)
    for r in recs.values():
        by[r["lang"]][r["verdict"]] += 1
        marker_x[r["lang"]][f"{'marked' if r['markers'] else 'unmarked'}_{r['verdict']}"] += 1
    res = {}
    for lg in sorted(by, key=lambda x: -by[x]["garbled"] / max(1, sum(by[x].values()) - by[x]["error"])):
        c = by[lg]
        n = sum(c.values()) - c["error"]
        res[lg] = {"n": n, "counts": dict(c), "garbled": round(c["garbled"] / max(1, n), 3),
                   "garbled_ci95": wilson(c["garbled"], n), "garbled_or_minor": round((c["garbled"] + c["minor"]) / max(1, n), 3),
                   "markers_vs_verdict": dict(marker_x[lg])}
        print(f"BOOK {lg:8s} n {n:3d} garbled {res[lg]['garbled']:.2f} {res[lg]['garbled_ci95']} minor {c['minor']} "
              f"clean {c['clean']} errors {c['error']} markers {dict(marker_x[lg])}", flush=True)
    (out / "bookcheck.json").write_text(json.dumps({"n_per_lang": a.n, "model": "pool:sol (GPT-6.1 Sol, mid key)",
                                                    "langs": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("EVAL_BOOKCHECK_DONE", flush=True)


if __name__ == "__main__":
    main()
