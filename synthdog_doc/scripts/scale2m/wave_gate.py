"""Gate of a rendered wave of the 2M run (scale-up reviews, 2026-11-30). Blocking checks stop the pipeline; warnings
are reported. Reads the acceptance report (verify_noreuse.py over all waves so far: the ledger is checked across waves)
and the wave's plan / finalise stats. A check whose input is missing from the report blocks (fail closed).

  python3 wave_gate.py --verify verify_all.json --wave 3: --plan <c>/w05/_plan.jsonl --stats <c>/w05/_exclude.stats.json
--wave is the wave's tag prefix in the report ("3:" = 4th root of the verify run; "" when it was verified alone).
exit 0 = pass, 1 = blocked, 3 = the gate itself failed (bad input, ...); prints one JSON line with every check.
"""
import argparse
import json
import sys
from collections import Counter

BLOCK_LANG_PAGES_DEFAULT = 0.95      # every language prints >= 95 % of its planned pages (a supply failure below that);
WARN_LANG_PAGES = 0.98       # 95-98 % is reported (the rehearsal printed 98.7 % of the plan overall)
BLOCK_TYPE_PAGES, WARN_TYPE_PAGES = 0.80, 0.95   # per language x document type: a language's total can pass with
                                                 # one type far short (newspaper pages without stories)
WARN_DUP_ALL, WARN_DUP_KIND = 0.015, 0.05
WARN_RENDER_ERR = 0.0005
WARN_EXAM_REMOVED = 0.15     # exam questions that repeated an earlier one (before repair)
WARN_EXAM_LOST = 0.08        # ... and stayed lost (not repaired)
WARN_EXAM_DROPPED = 0.03     # exams dropped for keeping < 60 % of their questions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", required=True)
    ap.add_argument("--wave", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--stats", default=None)
    ap.add_argument("--lang-block", type=float, default=BLOCK_LANG_PAGES_DEFAULT,
                    help="block below this share of a language's planned pages (books-only waves: 0.9)")
    a = ap.parse_args()
    v = json.loads(open(a.verify).read())
    plan = [json.loads(x) for x in open(a.plan, encoding="utf-8") if x.strip()]
    tag = a.wave.rstrip(":") or "_"
    block, warn, info = {}, {}, {}
    for k in ("ledger", "missing_chunks", "pages_by_lang", "eval_hits"):
        if k not in v:
            block[f"report_lacks_{k}"] = True
    # blocking
    led = v.get("ledger") or {}
    for k in ("packs_in_two_documents", "stories_on_two_pages", "pages_with_pack_not_planned_for_chunk",
              "story_not_planned_for_chunk"):
        if led.get(k):
            block[k] = led[k]
    miss = [c for c in v.get("missing_chunks") or [] if c.startswith(a.wave)]
    # a chunk the plan left without content (supply ran out: no document units, no stories, b12 report__vi__c14) has
    # nothing to render; it is a shortfall the page coverage below judges (its pages stay planned), not a lost render
    void = {c["tag"] for c in plan if not c.get("units") and not c.get("stories")}
    if any(c[len(a.wave):] in void for c in miss):
        warn["chunks_planned_empty"] = [c for c in miss if c[len(a.wave):] in void][:20]
    miss = [c for c in miss if c[len(a.wave):] not in void]
    if miss:
        block["empty_chunks"] = miss[:20]
    want = Counter()
    for c in plan:
        want[c["lang"]] += c["pages"]
    got = Counter((v.get("pages_by_lang") or {}).get(tag) or {})
    short = {lg: round(got[lg] / want[lg], 4) for lg in want if got[lg] < a.lang_block * want[lg]}
    if short:
        block["languages_below_95pct"] = short
    low = {lg: round(got[lg] / want[lg], 4) for lg in want
           if a.lang_block * want[lg] <= got[lg] < WARN_LANG_PAGES * want[lg]}
    if low:
        warn["languages_below_98pct"] = low
    want_t, got_t = Counter(), Counter((v.get("pages_by_lang_type") or {}).get(tag) or {})
    for c in plan:
        want_t[f"{c['lang']}|{c['doc_type']}"] += c["pages"]
    if got_t:                                 # (reports of older verify runs have no per-type counts)
        far = {k: round(got_t[k] / want_t[k], 4) for k in want_t if got_t[k] < BLOCK_TYPE_PAGES * want_t[k]}
        if far:
            block["language_types_below_80pct"] = far
        near_ = {k: round(got_t[k] / want_t[k], 4) for k in want_t
                 if BLOCK_TYPE_PAGES * want_t[k] <= got_t[k] < WARN_TYPE_PAGES * want_t[k]}
        if near_:
            warn["language_types_below_95pct"] = dict(sorted(near_.items(), key=lambda kv: kv[1])[:12])
    info["pages"] = sum(got.values())
    info["planned"] = sum(want.values())
    ev = (v.get("eval_hits") or {}).get(tag)       # paragraphs of the real eval set printed verbatim, >= 80 characters,
    exs = (v.get("eval_hit_examples") or {}).get(tag) or {}   # not template text (verify_noreuse.py)
    if ev is None and "eval_hits" in v:
        block["eval_hits_missing_for_wave"] = tag
    elif ev:
        block["eval_contamination"] = {"paragraphs": ev, "examples": exs.get("real", [])[:6]}
    for k, label in (("eval_hits_bench", "bench"), ("eval_hits_template", "template"), ("eval_hits_short", "short")):
        n = (v.get(k) or {}).get(tag)         # synthetic benchmarks (same generator), template packs, short lines
        if n:
            warn[f"eval_{label}_lines"] = {"lines": n, "examples": exs.get(label, [])[:3]}
    # warnings
    pages = v.get("pages") or 1
    errs = sum((v.get("render_errors") or {}).values())
    if errs / pages > WARN_RENDER_ERR:
        warn["render_error_rate"] = round(errs / pages, 5)
    tot = v.get("reuse_total") or {}
    if (tot.get("dup_para_share") or 0) > WARN_DUP_ALL:
        warn["dup_share_all"] = tot["dup_para_share"]
    for t, c in (v.get("reuse") or {}).items():
        if (c.get("dup_para_share") or 0) > WARN_DUP_KIND:
            warn[f"dup_share_{t}"] = c["dup_para_share"]
    if a.stats:
        st = json.loads(open(a.stats).read())
        q = Counter()
        for lg in st.values():
            q.update({k: x for k, x in (lg.get("exam_questions") or {}).items() if isinstance(x, int)})
        if q["questions"]:
            info["exam_questions"] = dict(q)
            if q["removed"] / q["questions"] > WARN_EXAM_REMOVED:
                warn["exam_removed_share"] = round(q["removed"] / q["questions"], 4)
            if (q["removed"] - q["repaired"]) / q["questions"] > WARN_EXAM_LOST:
                warn["exam_lost_share"] = round((q["removed"] - q["repaired"]) / q["questions"], 4)
            if q["exams"] and q["dropped_packs"] / q["exams"] > WARN_EXAM_DROPPED:
                warn["exam_dropped_share"] = round(q["dropped_packs"] / q["exams"], 4)
    res = {"wave": a.wave, "pass": not block, "block": block, "warn": warn, "info": info}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    sys.exit(0 if not block else 1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001   a crash must not read as "blocked" (exit 1)
        print(json.dumps({"gate_error": repr(e)[:400]}), flush=True)
        sys.exit(3)
