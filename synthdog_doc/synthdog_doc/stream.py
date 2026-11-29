"""No-reuse production: every piece of body text is printed on exactly one page.

A plan (scripts/content/plan_stream.py) splits the target pages of each language x document type into chunks. A chunk
is rendered by one worker process, unit after unit:

  doc  : one content pack (paper, exam, deck, report, lesson, feature) or one prose document (book) laid out on
         consecutive pages. Each page receives the items still unplaced; the layout engine fills the page; whatever it
         could not place -- including the unplaced tail of a split paragraph -- moves on to the next page. The document
         ends when its items run out (or at max_pages; the rest is discarded, never reused).
  page : a stand-alone page that draws from the chunk's own partition of the news pool (newspaper pages, magazine
         news-in-brief pages). A story is retired as soon as any of its blocks is printed; stories offered to a page
         but not printed go back to the partition.

Each page's meta records what it printed (`stream`: document id, page index, placed item ids or story ids), which is
the ledger the acceptance check audits.
"""
import random
import time

from . import corpus as C

STORY_PREFIX = "n:"


def build_spec(doc_type, lang, rng, version, alloc):
    """Build one page with the given content assignment (synchronous: no other page sees the assignment)."""
    from .doctypes import registry
    C.set_alloc(alloc)
    try:
        return registry.make(doc_type, lang, rng, version)
    finally:
        C.set_alloc(None)


def doc_items(doc_type, lang, version, unit, seed):
    """Ordered source items of a document (computed once, with a document-level random generator)."""
    from .doctypes import registry
    mod = registry.module(doc_type)
    rng = random.Random(f"{seed}|items|{unit['doc_id']}")
    C.set_alloc(dict(unit, mode="stream", stage="items"))
    try:
        items = mod.stream_items(rng, lang, version, doc_type)
    finally:
        C.set_alloc(None)
    for i, it in enumerate(items):
        it["src"] = str(i)
    return items


def advance(items, stats, tries, max_tries=2):
    """Items still to print after a page: unplaced items in order, a split paragraph replaced by its unplaced tail.

    An item the engine could not place on two consecutive pages (an equation too wide, a figure taller than any
    column) is dropped instead of being retried forever.
    """
    placed = set(stats.get("placed_src") or [])
    tails = {t["src"]: t for t in stats.get("tails") or []}
    order = {it["src"]: k for k, it in enumerate(items)}
    last = max((order[s] for s in placed if s in order), default=-1)
    out = []
    for k, it in enumerate(items):
        s = it["src"]
        if s in tails:
            t = tails[s]
            # the tail keeps the source item's references (section index ...) for running heads and roles
            out.append(dict(it, kind="tail", html=t["html"], cls=t.get("cls") or "", cat=t.get("cat") or "text_block",
                            tag=t.get("tag") or "p", of=it.get("of") or it["kind"]))
            continue
        if s in placed:
            continue
        if k < last:             # skipped although later items fitted (a float moved on, an equation too wide)
            tries[s] = tries.get(s, 0) + 1
            if tries[s] >= max_tries:
                continue
        out.append(it)
    return out


class StoryPool:
    """A chunk's partition of the news pool. Pages pick from `available()`; picks are reserved until the page is
    rendered, then printed stories are retired and the rest released."""

    def __init__(self, stories):
        self.stories = {s["_idx"]: s for s in stories}
        self.reserved = set()
        self.retired = set()

    def available(self):
        return [s for k, s in self.stories.items() if k not in self.reserved and k not in self.retired]

    def reserve(self, idx):
        self.reserved.add(idx)

    def settle(self, placed_ids):
        printed = {k for k in self.reserved if k in placed_ids}
        self.retired |= printed
        self.reserved.clear()
        return printed

    def left(self):
        return len(self.stories) - len(self.retired)


async def run_chunk(R, chunk, version, finalize, sink, do_degrade=True, out_dir=None):
    """Render all units of a chunk in order. Returns one meta / error record per page."""
    doc_type, lang, seed = chunk["doc_type"], chunk["lang"], chunk.get("seed", 1)
    idx = C.pack_index(lang, "news") if chunk.get("stories") else {}
    pool = StoryPool([idx[i] for i in chunk.get("stories") or [] if i in idx])
    results = []
    page_budget = chunk.get("pages")
    n_pages = 0
    for ui, unit in enumerate(chunk["units"]):
        if page_budget is not None and n_pages >= page_budget:
            break
        if unit["type"] == "doc":
            res = await _run_doc(R, chunk, unit, version, finalize, sink, do_degrade, out_dir, pool,
                                 None if page_budget is None else page_budget - n_pages)
        else:
            res = [await _run_page(R, chunk, unit, version, finalize, sink, do_degrade, out_dir, pool)]
        results += res
        n_pages += sum(1 for r in res if not r.get("error") and not r.get("doc_end"))
    if results:
        results[-1].setdefault("chunk_stats", {"stories_left": pool.left(), "stories_retired": len(pool.retired)})
    return results


def _needs_stories(unit):
    """Stand-alone pages filled from the chunk's story pool: newspaper pages (np..) and magazine news briefs (br..)."""
    return unit.get("type") != "doc" and str(unit.get("doc_id", "")).startswith(("np", "br"))


def _page_name(chunk, unit, i, version):
    """<type>__<lang>__v<version>__<chunk>-<doc>[_p<page>]: document ids restart in every chunk, so the chunk part
    (the plan tag's last field, e.g. c01) keeps names unique within a plan; still four "__" fields."""
    part = chunk["tag"].rsplit("__", 1)[-1] if chunk.get("tag") else "c00"
    return (f"{chunk['doc_type']}__{chunk['lang']}__v{version}__{part}-{unit['doc_id']}"
            + (f"_p{i:02d}" if i is not None else ""))


async def _render(R, chunk, alloc, rng, name, version, finalize, sink, do_degrade, out_dir):
    t0 = time.time()
    spec = build_spec(chunk["doc_type"], chunk["lang"], rng, version, alloc)
    png, gt = await R.render(spec, name)
    return spec, png, gt, t0


async def _run_doc(R, chunk, unit, version, finalize, sink, do_degrade, out_dir, pool, budget):
    seed = chunk.get("seed", 1)
    try:
        items = doc_items(chunk["doc_type"], chunk["lang"], version, unit, seed)
    except Exception as e:  # noqa: BLE001
        return [{"name": _page_name(chunk, unit, None, version), "error": f"items: {type(e).__name__}: {e}"}]
    tries, out = {}, []
    max_pages = min(unit.get("max_pages", 8), budget or 99)
    remaining = items
    first_body = next((it["src"] for it in items if not it["kind"].startswith("pg_")), None)
    for i in range(max_pages):
        if not remaining:
            break
        name = _page_name(chunk, unit, i, version)
        alloc = dict(unit, mode="stream", items=remaining, page_i=i, n_items=len(items), doc_seed=f"{seed}|{unit['doc_id']}",
                     pool=pool, first_body=first_body)
        rng = random.Random(f"{seed}|{unit['doc_id']}|{i}")
        try:
            spec, png, gt, t0 = await _render(R, chunk, alloc, rng, name, version, finalize, sink, do_degrade, out_dir)
            st = gt.get("stats") or {}
            placed = [s for s in st.get("placed_src") or [] if not s.startswith(STORY_PREFIX)]
            printed = _settle(pool, st)
            new_remaining = advance(remaining, st, tries)
            spec.meta["stream"] = {"doc": unit["doc_id"], "page": i, "pack": unit.get("pack_pid"),
                                   "placed": sorted(placed, key=lambda x: int(x) if x.isdigit() else 0),
                                   "tail_in": remaining[0]["src"] if remaining and remaining[0]["kind"] == "tail" else None,
                                   "left": len(new_remaining)}
            if printed:
                spec.meta["stream"]["stories"] = sorted(printed)
            m = finalize(name, spec, png, gt, out_dir, rng, do_degrade, sink=sink)
            m["sec"] = round(time.time() - t0, 2)
            out.append(m)
        except Exception as e:  # noqa: BLE001
            import traceback
            pool.settle(set())
            if i > 0 and type(e).__name__ == "EmptyPage":
                # the engine tried every remaining item on an empty page and none fitted (a table wider than the column
                # at its smallest font, a question taller than the page): the document ends here and its unplaced
                # items are discarded, never reused. Not a render error.
                out.append({"name": name, "doc_end": "unplaceable", "left": len(remaining)})
                break
            out.append({"name": name, "error": f"{type(e).__name__}: {e}", "tb": traceback.format_exc(limit=-8)})
            break
        if i > 0 and len(new_remaining) >= len(remaining) and not any(it["kind"] == "tail" for it in new_remaining):
            break                                   # nothing printed: stop instead of looping
        # (a first page may print only its front matter -- title, authors, a long abstract -- and leave the body to
        # the next page; a body page that prints nothing ends the document)
        remaining = new_remaining
    return out


def _settle(pool, st):
    """Retire the stories a page printed (any block of the story visible), release the other reserved ones."""
    placed_ids = {s[len(STORY_PREFIX):] for s in st.get("placed_src") or [] if s.startswith(STORY_PREFIX)}
    return pool.settle({k for k in pool.reserved if str(k) in placed_ids})


async def _run_page(R, chunk, unit, version, finalize, sink, do_degrade, out_dir, pool):
    seed = chunk.get("seed", 1)
    name = _page_name(chunk, unit, None, version)
    rng = random.Random(f"{seed}|{unit['doc_id']}")
    alloc = dict(unit, mode="stream", pool=pool, items=[], page_i=0, doc_seed=f"{seed}|{unit['doc_id']}")
    for attempt in range(3):
        try:
            spec, png, gt, t0 = await _render(R, chunk, alloc, rng, name, version, finalize, sink, do_degrade, out_dir)
            printed = _settle(pool, gt.get("stats") or {})
            spec.meta["stream"] = {"doc": unit["doc_id"], "page": 0, "stories": sorted(printed)}
            m = finalize(name, spec, png, gt, out_dir, rng, do_degrade, sink=sink)
            m["sec"] = round(time.time() - t0, 2)
            return m
        except Exception as e:  # noqa: BLE001
            pool.settle(set())
            if type(e).__name__ == "EmptyPage" and _needs_stories(unit) and len(pool.available()) < 3:
                # the chunk's stories are used up and this page drew no filler either: skip it (later pages may still
                # fill with tables / ads), it is not a render error (zh-Hans newspapers in the rehearsal)
                return {"name": name, "doc_end": "out_of_stories", "left": len(pool.available())}
            err = f"{type(e).__name__}: {e}"
            import traceback
            tb = traceback.format_exc(limit=-8)
    return {"name": name, "error": err, "tb": tb}
