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
  3. waves : a large library is generated and rendered in waves (one content directory each). With --waves every unit
             of this wave kept before it (in kind / index order) is a reference too, and with --prior so is every unit
             of the earlier waves: a pack or story that would print a paragraph already printed elsewhere is excluded
             by the same rule as an eval match, before planning, so no rendered page has to be dropped afterwards.

  python3 finalize_library.py --content /data/synthdog-doc/content_v2 --out exclude_eval.json --procs 20
  python3 finalize_library.py --content <jfs>/content_2m/w02 --waves --prior <jfs>/content_2m/w01 --skip-prose --out ...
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
# waves: a pack is dropped for text another pack already prints only when the shared text adds up to this many
# characters; a shared rubric line ("Read the passage and answer the questions that follow"), a stock table caption or
# a textbook formula is genre boilerplate, as in real documents (wave w01 with the eval rule dropped ~40 % of the exams
# for such lines)
DUP_CHARS = 200


def near(lsh, sigs, s, skip=None):
    for c in lsh.query(s):
        if c != skip and jaccard_est(s, sigs[c]) >= A.THR:
            return c
    return None


def _units(r):
    for key, s in A.strings(r):
        if key in A.FURNITURE:
            continue
        for part in re.split(r"\n+", s):
            t = A.norm(part)
            if len(t) >= A.PARA_MIN:
                yield key, t


def lang_job(args):
    lang, content, eval_dirs, prior, skip_prose, waves = args
    mh = MinHasher(64)
    st = {}
    # 1. prose paragraphs: keep the first occurrence in the language
    f = Path(content) / lang / "prose.jsonl"
    rows = [] if skip_prose else A.read_rows(f)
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
    # 3. earlier waves: their units are references too, in an index of their own so that a paragraph shared with an
    # eval page is always reported as an eval match (the stricter rule), never as wave boilerplate
    dlsh, dsigs, n_prior = LSH(16), {}, 0
    for pdir in prior:
        for kind in KINDS:
            for r in A.read_rows(Path(pdir) / lang / f"{kind}.jsonl"):
                if kind == "news" and r.get("is_news") is False:
                    continue
                for _, t in _units(r):
                    key = f"prior|{Path(pdir).name}|{kind}|{r.get('_idx')}|{n_prior}"
                    dsigs[key] = mh.signature(t)
                    dlsh.add(key, dsigs[key])
                    n_prior += 1
    st["prior_units"] = n_prior
    excl, released, examples, reason, tolerated = {}, {}, [], {}, {}
    for kind in KINDS:
        rows = A.read_rows(Path(content) / lang / f"{kind}.jsonl")
        for r in sorted(rows, key=lambda r: r.get("_idx", 0)) if waves else rows:
            if kind == "news" and r.get("is_news") is False:
                continue
            hits, units = [], list(_units(r))
            for key, t in units:
                s = mh.signature(t)
                c = near(lsh, sigs, s) or near(dlsh, dsigs, s)
                if c:
                    hits.append({"field": key, "chars": len(t), "eval_block": c, "text": t[:120]})
            dup = [h for h in hits if h["eval_block"].startswith(("self|", "prior|"))]
            ev = [h for h in hits if not h["eval_block"].startswith(("self|", "prior|"))]
            bad = [h for h in ev if h["field"] not in HEADINGS or h["chars"] >= LONG or h["eval_block"].startswith("v1|")]
            if not bad and sum(h["chars"] for h in dup) >= DUP_CHARS:
                bad = dup
            if bad:
                excl.setdefault(kind, []).append(r.get("_pid") or pid(lang, kind, r))
                why = bad[0]["eval_block"].split("|", 1)[0]
                reason[why] = reason.get(why, 0) + 1
                if len(examples) < 6:
                    examples.append(dict(bad[0], kind=kind, idx=r.get("_idx")))
                continue
            if ev:
                released[kind] = released.get(kind, 0) + 1
            if dup:
                tolerated[kind] = tolerated.get(kind, 0) + 1
            if waves:                     # a kept unit is a reference for the rest of this wave
                for j, (_, t) in enumerate(units):
                    key = f"self|{kind}|{r.get('_idx')}|{j}"
                    dsigs[key] = mh.signature(t)
                    dlsh.add(key, dsigs[key])
    st["eval_excluded"] = {k: len(v) for k, v in excl.items()}
    st["excluded_by"] = reason
    st["eval_released_heading_only"] = released
    st["dup_boilerplate_kept"] = tolerated
    return lang, st, excl, examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--content", required=True)
    ap.add_argument("--eval", default="/data/synthdog-doc/bench/bench900,/data/synthdog-doc/bench/bench1080,"
                                      "/data/synthdog-doc/evalset/release/v1")
    ap.add_argument("--langs", default="en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it")
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--prior", default="", help="content directories of the earlier waves (comma separated)")
    ap.add_argument("--skip-prose", action="store_true", help="the prose pool was deduplicated before the waves were cut")
    ap.add_argument("--waves", action="store_true", help="wave mode: units of this wave are checked against each other")
    a = ap.parse_args()
    evals = [e for e in a.eval.split(",") if e]
    prior = [p for p in a.prior.split(",") if p]
    ledger, stats = {"news": {}}, {}
    with ProcessPoolExecutor(a.procs) as ex:
        for lang, st, excl, exs in ex.map(lang_job, [(lg, a.content, evals, prior, a.skip_prose, a.waves or bool(prior))
                                                     for lg in a.langs.split(",")]):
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
