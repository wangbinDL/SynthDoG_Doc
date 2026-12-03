"""Verdict for every book document the 2M run cut from the library (v2 step 2): clean / minor / garbled, judged by
GPT-6.1 Sol (mid key route pool) on a ~3,000-character window of consecutive paragraphs, with the same prompt as
eval_bookcheck.py. A garbled document's pages are dropped from the v2 dataset (book_drop_list.py); minor ones are kept
and flagged.

Rows: library/<lang>/prose.jsonl lines below the largest roll cursor of any lane (rehearsal / canary / A / B), spam
documents included (they were skipped by the roll, the verdict is cheap). Each output line carries the row's _idx
(= plan pack_idx), its content hash pid(lang, "prose", row) (= page meta.stream.pack from w03 on), doc_id and url.
Resumable: rows already judged (verdict != error) are skipped.

  sol pass:  python3 book_doc_verdicts.py --out <dir> [--langs ar,ur] [--threads 384]
  gemini cross-check of a sample (calibration):  python3 book_doc_verdicts.py --out <dir> --judge gemini --sample 200
Writes <out>/<judge>/<lang>.jsonl and <out>/<judge>/_summary.json.
"""
import argparse
import json
import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_stream import pid  # noqa: E402
from synthdog_doc import llm  # noqa: E402
from synthdog_doc.judge import LNAME  # noqa: E402
from eval_bookcheck import PROMPT, window  # noqa: E402
from eval_quantify import BROKEN, J, doc_markers  # noqa: E402

RUN = Path("/data/synthdog-doc/scale-2m")
LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it".split(",")
_lock = threading.Lock()


def cursors():
    """Largest library line cut by any lane for each language."""
    cur = {}
    for f in (RUN / "fullA" / "roll_state.json", RUN / "fullB" / "roll_state.json", RUN / "canary" / "roll_state.json"):
        if f.exists():
            for lg, c in json.loads(f.read_text())["prose_cursor"].items():
                cur[lg] = max(cur.get(lg, 0), c["line"])
    return cur


def rows_of(lang, upto):
    out = []
    with open(J / "content_2m" / "library" / lang / "prose.jsonl", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= upto:
                break
            d = json.loads(line)
            out.append(d)
    return out


def judge_one(judge, lang, d, out):
    paras = [x for s in d.get("sections") or [] for x in s.get("paras") or []]
    text = window(paras, random.Random(f"v2|{lang}|{d.get('_idx')}"), size=3000)
    prompt = PROMPT.format(lname=LNAME[lang], text=text)
    obj = {"verdict": "error"}
    for _ in range(3):
        try:
            if judge == "sol":
                raw, meta = llm.call("pool:sol", prompt, max_tokens=4000, effort="low", key="mid", json_mode=True,
                                     timeout=300)
            else:
                raw, meta = llm.call(llm.gemini_model_for_key("mid"), prompt, max_tokens=8000, effort="high",
                                     key="mid", timeout=300)
            obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
            if obj.get("verdict") in ("clean", "minor", "garbled"):
                break
        except Exception as e:  # noqa: BLE001
            obj = {"verdict": "error", "evidence": repr(e)[:200]}
    rec = {"lang": lang, "idx": d.get("_idx"), "pid": pid(lang, "prose", d), "doc_id": d.get("doc_id"),
           "url": d.get("url"), "verdict": obj.get("verdict"), "damage": obj.get("damage"),
           "evidence": obj.get("evidence"), "markers": [k for k, v in doc_markers(lang, text).items() if v and k in BROKEN],
           "chars": sum(len(p) for p in paras)}
    with _lock, open(out / f"{lang}.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def load(path):
    recs = {}
    if path.exists():
        for x in open(path, encoding="utf-8"):
            try:
                r = json.loads(x)
            except ValueError:
                continue
            if r.get("verdict") != "error" or r["idx"] not in recs:
                recs[r["idx"]] = r
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default=",".join(LANGS))
    ap.add_argument("--judge", default="sol", choices=("sol", "gemini"))
    ap.add_argument("--sample", type=int, default=0, help="gemini: this many documents drawn from the sol verdicts")
    ap.add_argument("--threads", type=int, default=384)
    a = ap.parse_args()
    out = Path(a.out) / a.judge
    out.mkdir(parents=True, exist_ok=True)
    langs = a.langs.split(",")
    cur = cursors()
    jobs = []
    for lg in langs:
        done = {i for i, r in load(out / f"{lg}.jsonl").items() if r["verdict"] != "error"}
        rows = rows_of(lg, cur[lg])
        if a.judge == "gemini":          # stratified by the sol verdict so that the garbled precision can be measured
            sol = load(Path(a.out) / "sol" / f"{lg}.jsonl")
            per = max(1, a.sample // len(langs))
            by = {i: d for i, d in enumerate(rows)}
            pick = sorted(sol, key=lambda i: random.Random(f"cal|{lg}|{i}").random())[:per]
            rows = [by[i] for i in pick if i in by]
        jobs += [(lg, d) for d in rows if d.get("_idx") not in done]
        print(f"{lg} rows {cur[lg]} to judge {sum(1 for j in jobs if j[0] == lg)}", flush=True)
    random.Random(7).shuffle(jobs)            # spread the languages over the run
    if a.judge == "sol":
        llm.set_pool_cap("sol", max(8, a.threads // 4))
    with ThreadPoolExecutor(a.threads if a.judge == "sol" else 16) as ex:
        for k, _ in enumerate(ex.map(lambda j: judge_one(a.judge, j[0], j[1], out), jobs), 1):
            if k % 1000 == 0:
                print(f"judged {k} / {len(jobs)}", flush=True)
    summary = {}
    for lg in langs:
        c = Counter(r["verdict"] for r in load(out / f"{lg}.jsonl").values())
        n = sum(c.values()) - c["error"]
        summary[lg] = {"n": n, "counts": dict(c), "garbled": round(c["garbled"] / max(1, n), 3)}
        print(f"VERDICT {a.judge} {lg:8s} n {n:5d} garbled {summary[lg]['garbled']:.3f} {dict(c)}", flush=True)
    (out / "_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print("BOOK_VERDICTS_DONE", flush=True)


if __name__ == "__main__":
    main()
