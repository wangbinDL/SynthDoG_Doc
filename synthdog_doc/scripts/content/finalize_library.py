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
from synthdog_doc.langs import LANGS  # noqa: E402
from synthdog_doc.neardup import LSH, MinHasher, jaccard_est  # noqa: E402

import numpy as np  # noqa: E402

KINDS = ["paper", "exam", "ppt", "report", "lesson", "feature", "news", "prose"]
HEADINGS = {"title", "heading", "subhead", "objectives"}
LONG = 80
# waves: a pack is dropped for text another pack already prints only when the shared text adds up to this many
# characters; a shared rubric line ("Read the passage and answer the questions that follow"), a stock table caption or
# a textbook formula is genre boilerplate, as in real documents (wave w01 with the eval rule dropped ~40 % of the exams
# for such lines)
DUP_CHARS = 200          # space-less scripts (CJK, Thai); text with word spaces uses DUP_CHARS_SPACED: 200 Latin
DUP_CHARS_SPACED = 500   # letters are ~35 words, 200 Chinese characters a paragraph (wave w02 excluded 30-43 exams per
                         # language in Latin / Cyrillic scripts, 1-16 in Chinese / Japanese / Korean)
Q_KEEP = 0.6             # exams lose only their repeated questions; one that keeps < 60 % (or < 6) of them is dropped
Q_MIN = 6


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


def _was_printed(shown, lang, kind, r):
    if kind == "news":
        return r.get("_idx") in set((shown.get("stories") or {}).get(lang) or [])
    return (r.get("_pid") or pid(lang, kind, r)) in set((shown.get("packs") or {}).get(lang) or [])


def _q_hit(q, match):
    """True when a question repeats an eval page or an earlier pack (stem, options, sub-questions, passage, pairs)."""
    for key, text in A.strings(q):
        if key in A.FURNITURE:
            continue
        for part in re.split(r"\n+", text):
            t = A.norm(part)
            if len(t) >= A.PARA_MIN and match(t):
                return True
    return False


def _exam_split(r, match):
    """Section slots of an exam pack with its repeated questions taken out (None at their position) + the removed ones
    as (section, position, question)."""
    slots, removed = [], []
    for si, sec in enumerate(r.get("sections") or []):
        row = []
        for qi, q in enumerate(sec.get("questions") or []):
            if _q_hit(q, match):
                row.append(None)
                removed.append((si, qi, q))
            else:
                row.append(q)
        slots.append(row)
    return slots, removed


def _exam_rebuild(r, slots, n0, n_repaired=0):
    """The pack from its slots (empty ones dropped). None when fewer than max(Q_MIN, Q_KEEP x n) questions are left, n
    the exam's question count as generated (a carried exam is checked again in the next wave: _qdedup accumulates).
    The renderer numbers questions itself; marks and the question count in the instructions follow."""
    secs = [dict(sec, questions=[q for q in row if q is not None])
            for sec, row in zip(r.get("sections") or [], slots)]
    secs = [x for x in secs if x["questions"]]
    n1 = sum(len(x["questions"]) for x in secs)
    was = r.get("_qdedup") or {}
    n_gen = was.get("orig") or ((was.get("kept", n0) + was.get("removed", 0) - was.get("repaired", 0)) if was else n0)
    if n1 < max(Q_MIN, Q_KEEP * n_gen):
        return None
    if n1 == n0 and not n_repaired:
        return r
    out = dict(r, sections=secs, _qdedup={"orig": n_gen, "removed": was.get("removed", 0) + n0 - n1 + n_repaired,
                                          "repaired": was.get("repaired", 0) + n_repaired, "kept": n1})
    marks = [q.get("marks") for x in secs for q in x["questions"]]
    if marks and all(isinstance(m, (int, float)) for m in marks):
        out["max_marks"] = int(sum(marks))
    if isinstance(r.get("instructions"), list) and n1 != n0:
        out["instructions"] = [re.sub(rf"\b{n0}\b", str(n1), x) if isinstance(x, str) else x for x in r["instructions"]]
    return out


REPAIR_PROMPT = """You edit an exam paper written in {lname} ({subject}; {level}). Some of its questions repeat questions
printed in other papers and must be replaced. For each question below write ONE new question for the same paper: same
"type", same "marks", same syllabus topic and difficulty, same answer format, but a different situation, different numbers
and different names -- not a paraphrase of the original and not a standard textbook example. Keep inline LaTeX $...$ for
formulas. Write in {lname}.
QUESTIONS TO REPLACE (JSON): {questions}
Return ONLY JSON: {{"questions": [one object per input question, in the same order, with the same keys]}}"""


def _repair(lang, r, removed, key="mid"):
    """New questions for the removed ones (one Sol call per exam); None where the answer is unusable."""
    from synthdog_doc import llm   # noqa: PLC0415
    qs = [q for _, _, q in removed]
    keep = ("type", "stem", "options", "pairs", "passage", "subquestions", "marks")
    prompt = REPAIR_PROMPT.format(lname=LANGS[lang].name, subject=r.get("subject", ""), level=r.get("level", ""),
                                  questions=json.dumps([{k: q[k] for k in keep if k in q} for q in qs], ensure_ascii=False))
    try:
        text, _ = llm.call("pool:sol", prompt, max_tokens=8000, effort="low", key=key, json_mode=True, retries=3)
        ans = llm.extract_json(text)
        ans = ans.get("questions") if isinstance(ans, dict) else ans
    except Exception:  # noqa: BLE001
        return [None] * len(qs)
    out = []
    for i, q in enumerate(qs):
        a = ans[i] if isinstance(ans, list) and i < len(ans) else None
        ok = isinstance(a, dict) and a.get("type") == q.get("type") and isinstance(a.get("stem"), str) and a["stem"].strip()
        if ok and q.get("type") == "mcq":
            ok = isinstance(a.get("options"), list) and len(a["options"]) >= 3
        if ok and q.get("type") == "match":
            ok = isinstance(a.get("pairs"), list) and len(a["pairs"]) >= 3
        if ok and q.get("type") == "passage":
            ok = isinstance(a.get("passage"), str) and len(a["passage"]) > 200
        out.append(dict(q, **{k: a[k] for k in keep if k in a and k != "marks"}, has_figure=False,
                            figure_kind="none", _repaired=True) if ok else None)
    return out


def _unit_sigs(cache_dir, pdir, lang, kind, rows, mh):
    """{(_idx, unit number): MinHash signature} of every unit of an earlier wave's <kind>.jsonl, kept in
    <cache_dir>/<wave>/<lang>__<kind>.npz: an earlier wave is finalised and frozen, so its signatures are computed once
    (keyed by the file's size and mtime) instead of in every later wave (~170 us per unit; ~1.3M units per language
    by the end of the run)."""
    f = Path(pdir) / lang / f"{kind}.jsonl"
    if not cache_dir or not f.exists():
        return {}
    st = f.stat()
    cache = Path(cache_dir) / Path(pdir).name / f"{lang}__{kind}.npz"
    if cache.exists():
        try:
            z = np.load(cache)
            if int(z["size"]) == st.st_size and float(z["mtime"]) == st.st_mtime:
                return {(int(i), int(j)): sg for i, j, sg in zip(z["idx"], z["j"], z["sig"])}
        except Exception:  # noqa: BLE001   (a partial / old cache file is rebuilt)
            pass
    idx, js, sigs = [], [], []
    for r in rows:
        if not isinstance(r.get("_idx"), int):
            continue
        for j, (_, t) in enumerate(_units(r)):
            idx.append(r["_idx"])
            js.append(j)
            sigs.append(mh.signature(t))
    arr = np.array(sigs, dtype=np.uint64).reshape(-1, mh.n)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_name(cache.stem + ".tmp.npz")
        np.savez(tmp, idx=np.array(idx, dtype=np.int64), j=np.array(js, dtype=np.int32), sig=arr,
                 size=st.st_size, mtime=st.st_mtime)
        tmp.replace(cache)
    except OSError:
        pass
    return {(i, j): sg for i, j, sg in zip(idx, js, arr)}


def _exam_base(f):
    """Exams of a wave as generated: <f>.orig (written before the first rewrite) plus rows appended to f after it."""
    orig = f.with_suffix(".jsonl.orig")
    if not orig.exists():
        return A.read_rows(f)
    rows = A.read_rows(orig)
    have = {r.get("_idx") for r in rows}
    return rows + [r for r in A.read_rows(f) if r.get("_idx") not in have]


def lang_job(args):
    lang, content, eval_dirs, prior, skip_prose, waves, printed, repair, sig_cache = args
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
        shown = (printed or {}).get(Path(pdir).name)   # only what that wave printed (its unprinted packs roll over)
        shown_p = set(((shown or {}).get("packs") or {}).get(lang) or [])
        shown_s = set(((shown or {}).get("stories") or {}).get(lang) or [])
        for kind in KINDS:
            rows = A.read_rows(Path(pdir) / lang / f"{kind}.jsonl")
            cached = _unit_sigs(sig_cache, pdir, lang, kind, rows, mh)
            for r in rows:
                if kind == "news" and r.get("is_news") is False:
                    continue
                if shown is not None and not (r.get("_idx") in shown_s if kind == "news"
                                              else (r.get("_pid") or pid(lang, kind, r)) in shown_p):
                    continue
                for j, (_, t) in enumerate(_units(r)):
                    key = f"prior|{Path(pdir).name}|{kind}|{r.get('_idx')}|{n_prior}"
                    sg = cached.get((r.get("_idx"), j))
                    dsigs[key] = sg if sg is not None else mh.signature(t)
                    dlsh.add(key, dsigs[key])
                    n_prior += 1
    st["prior_units"] = n_prior
    excl, released, examples, reason, tolerated, qtot, cleaned = {}, {}, [], {}, {}, {}, {}
    dup_chars = DUP_CHARS if LANGS[lang].segment in ("cjk", "thai") else DUP_CHARS_SPACED
    match = lambda t: near(lsh, sigs, mh.signature(t)) or near(dlsh, dsigs, mh.signature(t))   # noqa: E731
    pending = []

    def _exam_done(r, slots, n0, n_rep):
        out = _exam_rebuild(r, slots, n0, n_rep)
        if out is None:
            excl.setdefault("exam", []).append(r.get("_pid") or pid(lang, "exam", r))
            reason["exam_questions"] = reason.get("exam_questions", 0) + 1
            qtot["dropped_packs"] = qtot.get("dropped_packs", 0) + 1
        elif out is not r:
            cleaned[r["_idx"]] = out
            qtot["cleaned_packs"] = qtot.get("cleaned_packs", 0) + 1

    for kind in KINDS:
        if kind == "exam":
            cleaned = {}
        src = Path(content) / lang / f"{kind}.jsonl"
        if kind == "exam" and waves:
            rows = _exam_base(src)                    # a rerun starts from the exams as they were before this pass
        else:
            rows = A.read_rows(src)
        for r in sorted(rows, key=lambda r: r.get("_idx", 0)) if waves else rows:
            if kind == "news" and r.get("is_news") is False:
                continue
            if kind == "exam" and waves:      # exams: by question, not by pack (see _exam_split / _repair)
                shell = dict(r, sections=[{k: v for k, v in sec.items() if k != "questions"}
                                          for sec in r.get("sections") or []])
                ev = []
                for key, t in _units(shell):            # the rest of the exam: eval sets only (headings repeat)
                    c = near(lsh, sigs, mh.signature(t))
                    if c:
                        ev.append({"field": key, "chars": len(t), "eval_block": c, "text": t[:120]})
                bad = [h for h in ev if h["field"] not in HEADINGS or h["chars"] >= LONG or h["eval_block"].startswith("v1|")]
                if bad:
                    excl.setdefault("exam", []).append(r.get("_pid") or pid(lang, "exam", r))
                    why = bad[0]["eval_block"].split("|", 1)[0]
                    reason[why] = reason.get(why, 0) + 1
                    if len(examples) < 6:
                        examples.append(dict(bad[0], kind=kind, idx=r.get("_idx")))
                    continue
                if ev:
                    released[kind] = released.get(kind, 0) + 1
                slots, removed = _exam_split(r, match)
                n0 = sum(len(row) for row in slots)
                qtot["exams"] = qtot.get("exams", 0) + 1
                qtot["questions"] = qtot.get("questions", 0) + n0
                qtot["removed"] = qtot.get("removed", 0) + len(removed)
                kept = dict(r, sections=[dict(sec, questions=[q for q in row if q is not None])
                                         for sec, row in zip(r.get("sections") or [], slots)])
                for j, (_, t) in enumerate(_units(kept)):
                    key = f"self|exam|{r.get('_idx')}|{j}"
                    dsigs[key] = mh.signature(t)
                    dlsh.add(key, dsigs[key])
                if removed and repair:
                    pending.append((r, slots, removed, n0))
                else:
                    _exam_done(r, slots, n0, 0)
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
            if not bad and kind != "exam" and sum(h["chars"] for h in dup) >= dup_chars:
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
        if kind == "exam" and pending:                 # repair pass: new questions for the removed ones, in parallel,
            from concurrent.futures import ThreadPoolExecutor as _TP   # noqa: PLC0415
            from synthdog_doc import llm   # noqa: PLC0415
            import os as _os   # noqa: PLC0415   (2M canary: 8 threads / language made the repair ~half of finalize)
            llm.set_pool_cap("sol", int(_os.environ.get("REPAIR_CAP", 6)))   # then checked in index order like any
            with _TP(int(_os.environ.get("REPAIR_THREADS", 24))) as tp:       # other unit
                answers = list(tp.map(lambda x: _repair(lang, x[0], x[2]), pending))
            for (r, slots, removed, n0), new in zip(pending, answers):
                n_rep = 0
                for (si, qi, _), q in zip(removed, new):
                    if q is None:
                        qtot["repair_invalid"] = qtot.get("repair_invalid", 0) + 1
                        continue
                    if _q_hit(q, match):
                        qtot["repair_rehit"] = qtot.get("repair_rehit", 0) + 1
                        continue
                    slots[si][qi] = q
                    n_rep += 1
                    for j, (_, t) in enumerate(_units({"q": q})):
                        key = f"self|exam|{r.get('_idx')}|r{qi}.{si}.{j}"
                        dsigs[key] = mh.signature(t)
                        dlsh.add(key, dsigs[key])
                qtot["repaired"] = qtot.get("repaired", 0) + n_rep
                _exam_done(r, slots, n0, n_rep)
        f = Path(content) / lang / "exam.jsonl"
        if kind == "exam" and (cleaned or f.with_suffix(".jsonl.orig").exists()):   # rewrite the wave's file
            base = _exam_base(f)
            if not f.with_suffix(".jsonl.orig").exists():
                shutil.copy2(f, f.with_suffix(".jsonl.orig"))
            rows = [cleaned.get(x.get("_idx"), x) for x in base]
            tmp = f.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
            tmp.replace(f)
    st["exam_questions"] = qtot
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
    ap.add_argument("--repair-exams", action="store_true", help="replace repeated exam questions with new ones (Sol, mid key)")
    ap.add_argument("--sig-cache", default=None, help="dir for the MinHash signatures of earlier waves' units (computed "
                                                      "once per wave, reused by every later wave)")
    ap.add_argument("--prior-printed", default=None, help="JSON {wave: {packs: {lang: [pid]}, stories: {lang: [idx]}}} "
                                                          "(verify_noreuse.py --printed-out): only printed prior items")
    a = ap.parse_args()
    evals = [e for e in a.eval.split(",") if e]
    prior = [p for p in a.prior.split(",") if p]
    printed = json.loads(Path(a.prior_printed).read_text()) if a.prior_printed else None
    ledger, stats = {"news": {}}, {}
    with ProcessPoolExecutor(a.procs) as ex:
        for lang, st, excl, exs in ex.map(lang_job, [(lg, a.content, evals, prior, a.skip_prose, a.waves or bool(prior),
                                                      printed, a.repair_exams, a.sig_cache)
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
