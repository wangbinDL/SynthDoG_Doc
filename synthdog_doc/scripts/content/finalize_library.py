"""Last step before planning a no-reuse run: clean the book documents and fence off the evaluation material.

  1. prose : real PDF documents repeat boilerplate across documents (filing templates, statutes); a paragraph that is a
             near-duplicate (MinHash, Jaccard >= 0.6) of a paragraph kept earlier in the language is removed from the
             later document, so no paragraph is printed twice. The original file is kept as prose.jsonl.orig.
  2. eval  : every pack / story / book document with a paragraph that is a near-duplicate of a page of the eval sets
             (synthetic bench900 / bench1080, real release/v1) goes into an exclusion ledger in plan_stream.py's
             --exclude-ledger format, unless all its matches are short genre headings ("Part I. Multiple choice
             (10 marks)", shared by every exam of a language): a match in a body field, of >= 80 characters, or with a
             page of the real set excludes the document. Genre boilerplate fields (exam instructions, affiliations,
             references ...) are not compared.

  python3 finalize_library.py --content /data/synthdog-doc/content_v2 --out exclude_eval.json --procs 20
"""
import argparse
import json
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import audit_neardup as A  # noqa: E402
from plan_stream import pid  # noqa: E402
from synthdog_doc.neardup import LSH, MinHasher, jaccard_est  # noqa: E402

KINDS = ["paper", "exam", "ppt", "report", "lesson", "feature", "news", "prose"]
HEADINGS = {"title", "heading", "subhead", "objectives"}
LONG = 80


def near(lsh, sigs, s, skip=None):
    for c in lsh.query(s):
        if c != skip and jaccard_est(s, sigs[c]) >= A.THR:
            return c
    return None


def lang_job(args):
    lang, content, eval_dirs = args
    mh = MinHasher(64)
    st = {}
    # 1. prose paragraphs: keep the first occurrence in the language
    f = Path(content) / lang / "prose.jsonl"
    rows = A.read_rows(f)
    lsh, sigs, dropped, kept = LSH(16), {}, 0, 0
    for r in sorted(rows, key=lambda r: r.get("_idx", 0)):
        for sct in r.get("sections") or []:
            out = []
            for p in sct.get("paras") or []:
                t = A.norm(p)
                if len(t) < A.PARA_MIN:
                    out.append(p)
                    continue
                s = mh.signature(t)
                if near(lsh, sigs, s):
                    dropped += 1
                    continue
                key = f"{r.get('_idx')}|{len(sigs)}"
                sigs[key] = s
                lsh.add(key, s)
                kept += 1
                out.append(p)
            sct["paras"] = out
    if dropped:
        orig = f.with_suffix(".jsonl.orig")
        if not orig.exists():
            shutil.copy2(f, orig)
        tmp = f.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        tmp.replace(f)
    st["prose_paras_kept"], st["prose_paras_dropped"] = kept, dropped
    # 2. eval references
    lsh, sigs = LSH(16), {}
    for ed in eval_dirs:
        g = Path(ed) / "omnidocbench_gt.json"
        if not g.exists():
            continue
        for page in json.loads(g.read_text(encoding="utf-8")):
            name = (page.get("page_info") or {}).get("image_path") or ""
            if f"__{lang}__" not in name:
                continue
            for bi, b in enumerate(page.get("layout_dets") or []):
                t = A.norm(b.get("text") or "")
                if len(t) >= A.PARA_MIN:
                    key = f"{Path(ed).name}|{name}|{bi}"
                    sigs[key] = mh.signature(t)
                    lsh.add(key, sigs[key])
    excl, released, examples = {}, {}, []
    for kind in KINDS:
        for r in A.read_rows(Path(content) / lang / f"{kind}.jsonl"):
            if kind == "news" and r.get("is_news") is False:
                continue
            hits = []
            for key, s in A.strings(r):
                if key in A.FURNITURE:
                    continue
                for part in re.split(r"\n+", s):
                    t = A.norm(part)
                    if len(t) >= A.PARA_MIN:
                        c = near(lsh, sigs, mh.signature(t))
                        if c:
                            hits.append({"field": key, "chars": len(t), "eval_block": c, "text": t[:120]})
            if not hits:
                continue
            if any(h["field"] not in HEADINGS or h["chars"] >= LONG or h["eval_block"].startswith("v1|") for h in hits):
                excl.setdefault(kind, []).append(r.get("_pid") or pid(lang, kind, r))
                if len(examples) < 6:
                    examples.append(dict(hits[0], kind=kind, idx=r.get("_idx")))
            else:
                released[kind] = released.get(kind, 0) + 1
    st["eval_excluded"] = {k: len(v) for k, v in excl.items()}
    st["eval_released_heading_only"] = released
    return lang, st, excl, examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--content", required=True)
    ap.add_argument("--eval", default="/data/synthdog-doc/bench/bench900,/data/synthdog-doc/bench/bench1080,"
                                      "/data/synthdog-doc/evalset/release/v1")
    ap.add_argument("--langs", default="en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=20)
    a = ap.parse_args()
    evals = [e for e in a.eval.split(",") if e]
    ledger, stats = {"news": {}}, {}
    with ProcessPoolExecutor(a.procs) as ex:
        for lang, st, excl, exs in ex.map(lang_job, [(lg, a.content, evals) for lg in a.langs.split(",")]):
            stats[lang] = dict(st, examples=exs)
            for kind, pids in excl.items():
                if kind == "news":
                    ledger["news"][lang] = pids
                else:
                    ledger.setdefault(lang, {})[kind] = pids
            print(lang, json.dumps(st), flush=True)
    Path(a.out).write_text(json.dumps(ledger, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(a.out).with_suffix(".stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print("FINALIZE_DONE", flush=True)


if __name__ == "__main__":
    main()
