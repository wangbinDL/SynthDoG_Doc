"""Next wave of the 2M run: what the previous wave did not print + new material sized by demand (scale-up rehearsal
review, 2026-11-30).

A wave prints only part of what it holds (the plan fills a page budget and offers ~1.3x the documents a chunk needs).
Items that passed finalisation but were not printed -- packs, book documents, news stories -- are carried into the next
wave (unprinted, so not a reuse: finalize_library.py checks them again against everything printed since and inside the
new wave). An item is carried at most MAX_ROLLS times (_roll_n on the row), then retired. New material tops every
language x kind up to a target -- the larger of FACTOR x what a wave prints (mean of the last 3 waves) and OFFER_MARGIN
x what the plan offers (plan_stream fills its chunks front to back: with less supply the last chunk of a type stays
empty) -- divided by the share of new items that turned out usable in the previous wave:
  packs      -> gen_packs.py --ranges <next>/_ranges.json (job index ranges continue per language x kind, never reused)
  book docs  -> cut from library/<lang>/prose.jsonl at a per-language cursor (spam documents skipped)
  news       -> raw articles cut from the news pools (--news-pools, in order) at a per-language cursor; articles whose
                id / url went into an earlier wave (<wave>/_news_ids) are skipped, so a rebuilt pool can take over
Carried photos are kept if the renderer would still show them (file present, text / overlay tags of the run's photo
pool, SDD_ASSET_DIR); an item that had photos and lost them all to that check is re-assigned by photo_assign.py in phase
2 (an item for which no fitting photo was found keeps its empty row and is not asked again). Carried news get new story
numbers (_idx = ROLL_BASE + k): a wave's story numbers are the line numbers of its own news pool file.

  SDD_ASSET_DIR=<jfs>/assets_2m_full python3 wave_roll.py --root <jfs>/content_2m --prev w03 --next w04 \
      --printed printed_w03.json [--state roll_state.json]
The state (job index / cursors / printed per wave) chains through the waves: it is read from <prev>/_roll_state.json
(--state only when the previous wave has none, defaults only when no wave has one) and written to
<next>/_roll_state.json (and --state).
writes <root>/<next>/: <lang>/{paper,...,feature,prose,news}.jsonl and their side files (carried rows), news_pool/<lang>
.jsonl (new raw articles, input of news_edit.py), _news_ids/<lang>.txt, _ranges.json, _wave.json, _roll.json; the state
(job index / cursors / printed per wave) is written last, so a killed run is simply rerun (files are rewritten whole).
"""
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "content"))

KINDS = ["paper", "exam", "ppt", "report", "lesson", "feature"]
X_SIDE = {"paper": "paper_x", "report": "report_x"}       # text enrichment (pack_enrich.py): carried with the pack
PHOTO_SIDE = {"ppt": "ppt_photos", "lesson": "lesson_photos", "feature": "feature_photos", "news": "news_photos"}
MAX_ROLLS = 2
FACTOR = 1.5          # supply vs what a wave prints
OFFER_MARGIN = 1.15   # supply vs what the plan offers (finalize of the next wave still drops a few)
MIN_YIELD = 0.4       # usable share assumed at least for packs / book docs (w02's exams were cut by the old
                      # whole-exam rule: 46 %); 0.85 until b12: vi reports kept ~70 % (formulaic highlight lines near
                      # earlier ones), so the vi report supply fell short wave after wave and left a chunk empty;
                      # 0.6 until b14: vi's measured new-row yield was 0.574 and rising exclusions (80 -> 124 a wave)
                      # would have crossed it again; 0.5 until b23: vi reports measured 0.46-0.49 at b21 / b22 (164
                      # excluded a wave) -- with the 1.15 offer margin a shortfall now needs < 0.35
ROLL_BASE = 10_000_000
LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it"


def pid(lang, kind, row):
    """Pack id of a row without a stored one (= plan_stream.pid): underscore fields such as _idx / _roll_n are not part
    of it, so a carried row keeps its id."""
    body = json.dumps({k: v for k, v in row.items() if not k.startswith("_")}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(f"{lang}|{kind}|{body}".encode("utf-8")).hexdigest()[:12]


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


def effective(side, pids):
    """Side rows as the renderer merges them (corpus.packs): made for the current pack version, last line per _idx."""
    return {d.get("_idx"): d for d in side if not d.get("_pid") or d.get("_pid") == pids.get(d.get("_idx"))}


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def line_offset(path, n):
    """Byte offset of line n (one scan when a cursor is first set; afterwards cursors are offsets)."""
    off = 0
    with open(path, "rb") as f:
        for k, b in enumerate(f):
            if k >= n:
                break
            off += len(b)
    return off


def take(path, cur, n, skip):
    """Up to n rows of path from cursor {offset, line}; rows for which skip(row) is true are passed over.
    Returns (rows, new cursor, skipped, file ended)."""
    got, skipped = [], 0
    off, line = cur["offset"], cur["line"]
    with open(path, "rb") as f:
        f.seek(off)
        while len(got) < n:
            b = f.readline()
            if not b:
                return got, {"offset": off, "line": line}, skipped, True
            off, line = off + len(b), line + 1
            try:
                r = json.loads(b)
            except ValueError:
                skipped += 1
                continue
            if skip(r):
                skipped += 1
                continue
            got.append(r)
    return got, {"offset": off, "line": line}, skipped, False


def plan_offer(pages, chunk_pages, slack):
    """Document units per pack kind and stories the plan asks for, per language (same arithmetic as plan_stream.py;
    magazine stand-alone pages at their expected share)."""
    import plan_stream as PS   # noqa: PLC0415
    offer, stories = Counter(), 0.0
    n_chunks = max(1, round(pages / chunk_pages))
    budgets = [pages // n_chunks + (1 if k < pages % n_chunks else 0) for k in range(n_chunks)]
    for t in PS.DOC_TYPES:
        kind = PS.PACK_KIND.get(t)
        for b in budgets:
            if t == "newspaper":
                stories += b * PS.STORIES["newspaper"]
                continue
            n_doc = b
            if t == "magazine":
                alone = {role: b * share for role, share in PS.MAG_PAGES.items()}
                n_doc = b - sum(alone.values())
                stories += sum(n * PS.STORIES.get(role, 0) for role, n in alone.items())
            n_units = max(1, int(round(n_doc / PS.PAGES_PER_DOC[kind] * PS.SLACK_KIND.get(kind, slack))))
            offer[kind] += n_units
            if t == "magazine":
                stories += PS.STORIES["feature_filler"] * 2 * n_units
    offer["news"] = math.ceil(stories)
    return offer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prev", required=True)
    ap.add_argument("--next", required=True)
    ap.add_argument("--printed", required=True, help="verify_noreuse.py --printed-out JSON holding the previous wave")
    ap.add_argument("--printed-key", default=None, help="the previous wave's key in --printed (its render dir name; "
                                                        "default --prev)")
    ap.add_argument("--state", default=None, help="extra copy of the state; read only if --prev has none")
    ap.add_argument("--factor", type=float, default=FACTOR)
    ap.add_argument("--offer-margin", type=float, default=OFFER_MARGIN)
    ap.add_argument("--min-yield", type=float, default=MIN_YIELD)
    ap.add_argument("--plan-pages", type=int, default=111, help="wave_plan.sh pages per language x type")
    ap.add_argument("--chunk-pages", type=int, default=37)
    ap.add_argument("--slack", type=float, default=1.3)
    ap.add_argument("--langs", default=LANGS)
    ap.add_argument("--news-pools", default="news_pool", help="news pools under --root (dirs of <lang>.jsonl), in order")
    ap.add_argument("--init-idx", type=int, default=300, help="first job index of every language x kind (new state)")
    ap.add_argument("--init-prose", type=int, default=120, help="first library row of the book documents (new state)")
    ap.add_argument("--init-news", type=int, default=5200, help="first row of the first news pool (new state)")
    a = ap.parse_args()
    if not os.environ.get("SDD_ASSET_DIR"):
        sys.exit("SDD_ASSET_DIR must name the run's photo pool (carried photos are checked against its tags)")
    root, prev, nxt = Path(a.root), Path(a.root) / a.prev, Path(a.root) / a.next
    done = nxt / "_roll_state.json"
    if done.exists() and a.next in json.loads(done.read_text())["waves"]:
        print("WAVE_ROLL_ALREADY_DONE", a.next, flush=True)
        return
    st_path = Path(a.state) if a.state else None
    if (prev / "_roll_state.json").exists():
        state = json.loads((prev / "_roll_state.json").read_text())
    elif st_path and st_path.exists():
        state = json.loads(st_path.read_text())
    else:
        others = [str(p) for p in root.glob("*/_roll_state.json") if p.parent.name != a.next]
        if others:            # a fresh state would reuse job indices / book documents / news rows of those waves
            sys.exit(f"{a.prev} has no _roll_state.json but {others[0]} exists: roll from the latest rolled wave")
        state = {"waves": [], "next_idx": {}, "per_wave": {}, "yield": {}, "prose_cursor": {}, "news_cursor": {}}
    if a.next in state["waves"]:
        sys.exit(f"the state of {a.prev} already lists {a.next}")
    if (nxt / "_gen_started").exists():          # wave_gen.sh marks it: its packs would be overwritten
        sys.exit(f"generation already started in {nxt}: not rolling into it")
    os.environ["SDD_CONTENT_DIR"] = str(prev)          # corpus reads the previous wave: what the renderer accepts there
    from synthdog_doc import corpus as C   # noqa: PLC0415
    from seed_prose import spam_doc   # noqa: PLC0415

    def photo_ok(p, lang, kind):
        return (Path(p.get("path", "")).exists() and C._text_ok(p.get("path"), lang)
                and not (kind in ("news", "feature", "ppt") and C._RESEARCH_FIG.search(p.get("subject", ""))))

    printed = json.loads(Path(a.printed).read_text())[a.printed_key or a.prev]
    excluded = json.loads((prev / "_exclude.json").read_text())        # the previous wave must have been finalised
    pools = [p for p in a.news_pools.split(",") if p]
    offer = plan_offer(a.plan_pages, a.chunk_pages, a.slack)
    raw_prev = {lang: sum(1 for _ in open(prev / "news_pool" / f"{lang}.jsonl", encoding="utf-8"))
                if (prev / "news_pool" / f"{lang}.jsonl").exists() else 0 for lang in a.langs.split(",")}
    tot = {k: Counter() for k in KINDS + ["prose", "news"]}
    ranges, wave_meta, new_state = {}, {"prose": {}, "news": {}}, json.loads(json.dumps(state))
    for lang in a.langs.split(","):
        shown_p = set((printed.get("packs") or {}).get(lang) or [])
        shown_s = set((printed.get("stories") or {}).get(lang) or [])
        bad = {k: set(v) for k, v in (excluded.get(lang) or {}).items()}
        bad["news"] = set((excluded.get("news") or {}).get(lang) or [])
        ranges[lang] = {}
        for kind in KINDS + ["prose", "news"]:
            src = rows(prev / lang / f"{kind}.jsonl")
            usable = set(C.pack_index(lang, kind))
            pids = {r.get("_idx"): r.get("_pid") for r in src}
            st, carry = tot[kind], []
            new_rows = new_ok = 0
            for r in src:
                fresh = not r.get("_roll_n")
                new_rows += fresh
                if kind == "news":
                    is_printed = r.get("_idx") in shown_s
                    p = pid(lang, kind, r)
                else:
                    p = r.get("_pid") or pid(lang, kind, r)
                    is_printed = p in shown_p
                if is_printed:
                    st["printed_prev"] += 1
                    new_ok += fresh
                    continue
                if p in bad.get(kind, ()):
                    st["excluded_prev"] += 1
                    continue
                if r.get("_idx") not in usable:
                    st["unusable_prev"] += 1
                    continue
                new_ok += fresh
                n = (r.get("_roll_n") or 0) + 1
                if n > MAX_ROLLS:
                    st["retired"] += 1
                    continue
                carry.append(dict(r, _roll_n=n, _roll_from=f"{a.prev}:{r.get('_idx')}"))
            old_idx = [r.get("_idx") for r in carry]
            if kind == "news":                              # story numbers of the new wave (see ROLL_BASE)
                for j, r in enumerate(carry):
                    r["_idx"] = ROLL_BASE + j
            st["carried"] += len(carry)
            # side files of the carried rows
            if kind in X_SIDE:
                eff = effective(rows(prev / lang / f"{X_SIDE[kind]}.jsonl"), pids)
                write_jsonl(nxt / lang / f"{X_SIDE[kind]}.jsonl", [eff[i] for i in old_idx if i in eff])
            if kind in PHOTO_SIDE:
                eff = effective(rows(prev / lang / f"{PHOTO_SIDE[kind]}.jsonl"), pids)
                out = []
                for r, i in zip(carry, old_idx):
                    if i not in eff:
                        continue                            # never assigned: phase 2 assigns it
                    if not eff[i].get("photos"):            # no fitting photo was found (strict news: ~80 % of
                        out.append(dict(eff[i], _idx=r["_idx"]))   # stories): kept as is, not asked again
                        continue
                    ph = [q for q in eff[i]["photos"] if photo_ok(q, lang, kind)]
                    if ph:
                        out.append(dict(eff[i], _idx=r["_idx"], photos=ph))
                    else:                                   # every photo it had is now filtered: assigned again
                        st["photos_reassigned"] += 1
                write_jsonl(nxt / lang / f"{PHOTO_SIDE[kind]}.jsonl", out)
            # demand: FACTOR x printed per wave (last 3 waves) / usable share of new items
            key = f"{lang}|{kind}"
            n_printed = sum(1 for r in src if (r.get("_idx") in shown_s if kind == "news"
                                               else (r.get("_pid") or pid(lang, kind, r)) in shown_p))
            # printed per planned page (waves differ in size: the 2M lanes ramp from 111 to 555 pages per type)
            prev_pages = state.get("plan_pages") or 111
            hist = [x if isinstance(x, float) else x / 111 for x in state["per_wave"].get(key) or []]
            hist = (hist + [n_printed / prev_pages])[-3:]
            new_state["per_wave"][key] = hist
            target = max(math.ceil(a.factor * sum(hist) / len(hist) * a.plan_pages),
                         math.ceil(a.offer_margin * offer[kind]))
            need = max(0, target - len(carry))
            if kind == "news":                              # raw articles -> usable stories
                y = new_ok / raw_prev[lang] if raw_prev.get(lang) else state["yield"].get(key, 0.75)
                y = min(1.0, max(0.3, y))
            else:
                y = new_ok / new_rows if new_rows else state["yield"].get(key, 0.9)
                y = min(1.0, max(a.min_yield, y))
            new_state["yield"][key] = round(y, 4)
            n_new = math.ceil(need / y) if need else 0
            st["target"] += target
            st["new"] += n_new
            if kind in KINDS:
                write_jsonl(nxt / lang / f"{kind}.jsonl", carry)
                lo = state["next_idx"].get(key, a.init_idx)
                ranges[lang][kind] = [lo, lo + n_new]
                new_state["next_idx"][key] = lo + n_new
            elif kind == "prose":
                lib = root / "library" / lang / "prose.jsonl"
                cur = state["prose_cursor"].get(lang) or {"offset": line_offset(lib, a.init_prose), "line": a.init_prose}
                got, cur2, skipped, ended = take(lib, cur, n_new, lambda d: spam_doc(" ".join(
                    x for s in d.get("sections") or [] for x in s.get("paras") or [])))
                write_jsonl(nxt / lang / "prose.jsonl", carry + got)
                new_state["prose_cursor"][lang] = cur2
                wave_meta["prose"][lang] = {"rows": [cur["line"], cur2["line"]], "new": len(got), "spam_skipped": skipped,
                                            "library_ended": ended}
                st["spam_skipped"] += skipped
                st["short"] += n_new - len(got)
            else:
                write_jsonl(nxt / lang / "news.jsonl", carry)
                seen = set()                                # ids / urls of every article cut into a wave so far
                for wd in sorted(d for d in root.iterdir() if (d / "news_pool" / f"{lang}.jsonl").exists()):
                    if wd.name == a.next:
                        continue
                    ids = wd / "_news_ids" / f"{lang}.txt"
                    if not ids.exists():                    # a wave cut by wave_prep.py (w01, w02): cache its ids
                        arts = rows(wd / "news_pool" / f"{lang}.jsonl")
                        ids.parent.mkdir(parents=True, exist_ok=True)
                        tmp = ids.with_name(ids.name + ".tmp")
                        tmp.write_text("".join(f"{d.get('id') or ''}\t{d.get('url') or ''}\n" for d in arts),
                                       encoding="utf-8")
                        tmp.replace(ids)
                    seen.update(x for x in ids.read_text(encoding="utf-8").split() if x)
                st["seen_ids"] = max(st["seen_ids"], len(seen))
                cur = state["news_cursor"].get(lang)
                if not cur or cur.get("pool") not in pools:
                    first = root / pools[0] / f"{lang}.jsonl"
                    n0 = a.init_news if not cur else 0
                    cur = {"pool": pools[0], "offset": line_offset(first, n0) if n0 else 0, "line": n0}
                got, cut = [], []
                while len(got) < n_new:
                    f = root / cur["pool"] / f"{lang}.jsonl"
                    more, c2, skipped, ended = (take(f, cur, n_new - len(got),
                                                     lambda d: (d.get("id") or "") in seen or (d.get("url") or "") in seen)
                                                if f.exists() else ([], cur, 0, True))
                    got += more
                    cut.append({"pool": cur["pool"], "rows": [cur["line"], c2["line"]], "new": len(more),
                                "seen_skipped": skipped})
                    st["seen_skipped"] += skipped
                    cur = dict(c2, pool=cur["pool"])
                    if ended:
                        i = pools.index(cur["pool"])
                        if i + 1 >= len(pools):
                            break
                        cur = {"pool": pools[i + 1], "offset": 0, "line": 0}
                st["short"] += n_new - len(got)
                write_jsonl(nxt / "news_pool" / f"{lang}.jsonl", got)
                (nxt / "_news_ids").mkdir(parents=True, exist_ok=True)
                (nxt / "_news_ids" / f"{lang}.txt").write_text(
                    "".join(f"{d.get('id') or ''}\t{d.get('url') or ''}\n" for d in got), encoding="utf-8")
                new_state["news_cursor"][lang] = cur
                wave_meta["news"][lang] = {"cut": cut, "new": len(got)}
    (nxt / "_ranges.json").write_text(json.dumps(ranges, indent=1))
    (nxt / "_wave.json").write_text(json.dumps(dict(wave_meta, prev=a.prev, factor=a.factor, pools=pools), indent=1))
    summary = {k: dict(v) for k, v in tot.items()}
    (nxt / "_roll.json").write_text(json.dumps(summary, indent=1))
    new_state["waves"] = state["waves"] + [a.next]
    new_state["plan_pages"] = a.plan_pages
    for path in [nxt / "_roll_state.json"] + ([st_path] if st_path else []):    # the wave's copy is the one that counts
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(new_state))
        tmp.replace(path)
    print("WAVE_ROLL", a.prev, "->", a.next, json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
