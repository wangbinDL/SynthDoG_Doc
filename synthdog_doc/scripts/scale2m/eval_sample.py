"""Samples of the 2M dataset for the portal and the three-model review: one page per language x document type from
an early, a middle and the last wave of each lane (a07 / a16 / a25, b07 / b16 / b25: 20 x 9 x 3 = 540 pages).

For every page it writes
  portal: <portal>/s/<id>.jpg (thumbnail), l/<id>.jpg (large view), gt/<id>.json (ground truth scaled to the large view:
          block category, polygon, text; page markdown) -- browsed with a box overlay on the portal page
  review: <eval>/img/<id>.jpg (whole page, longest side 2000 px) and up to two native-resolution crops of 1-3
          consecutive ground-truth text lines (<eval>/crop/<id>__<k>.jpg) with their ground-truth text, so the judges
          can check that the annotation says exactly what is printed
and an index <eval>/samples.jsonl (+ <portal>/samples.json). id = <wave>__<page name> (page names repeat across waves).
Runs on a worker (JFS):  python3 eval_sample.py --portal <dir> --eval <dir> [--waves a07,a16,a25,b07,b16,b25]
"""
import argparse
import io
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")
TEXT_CATS = ("text_block", "title", "figure_caption", "table_caption", "header", "footer", "page_footnote",
             "reference", "abstract", "page_number", "table_footnote", "equation_caption")


ROOT_BASE = None          # --root-base: every wave under one root (the v2 dataset: scale2m_v2/<wave>)
DROPS = set()             # --drops: (wave, name) pages not in the dataset are never sampled


def root_of(wave):
    if ROOT_BASE:
        return Path(ROOT_BASE) / wave
    return J / ("scale2m_fullA" if wave.startswith("a") else "scale2m_fullB") / wave


def bbox(poly):
    xs, ys = poly[0::2], poly[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def crops_of(odb, im, rng, k=2):
    """Up to k crops of 1-3 consecutive annotated lines of different text blocks."""
    cands = []
    for b in odb.get("layout_dets") or []:
        lines = [ln for ln in b.get("line_with_spans") or [] if len((ln.get("text") or "").strip()) >= 4]
        if b.get("category_type") in TEXT_CATS and lines:
            cands.append(lines)
    rng.shuffle(cands)
    out = []
    W, H = im.size
    for lines in cands[:k]:
        n = min(len(lines), rng.choice([1, 2, 3]))
        s = rng.randrange(0, len(lines) - n + 1)
        sel = lines[s:s + n]
        boxes = [bbox(ln["poly"]) for ln in sel]
        x0, y0 = max(0, min(b[0] for b in boxes) - 12), max(0, min(b[1] for b in boxes) - 10)
        x1, y1 = min(W, max(b[2] for b in boxes) + 12), min(H, max(b[3] for b in boxes) + 10)
        if x1 - x0 < 20 or y1 - y0 < 10:
            continue
        c = im.crop((int(x0), int(y0), int(x1), int(y1)))
        if max(c.size) > 1800:
            c.thumbnail((1800, 1800))
        out.append((c, "\n".join(ln["text"] for ln in sel)))
    return out


def one(args):
    wave, lt, shard, seed, portal, ev = args
    rng = random.Random(f"{seed}|{wave}|{lt}")
    t = pq.read_table(str(shard), columns=["name", "doc_type", "lang", "branch", "width", "height", "image", "odb",
                                           "markdown", "meta"])
    rows = [r for r in t.to_pylist() if (wave, r["name"]) not in DROPS]
    if not rows:
        return None
    r = rows[rng.randrange(len(rows))]
    sid = f"{wave}__{r['name']}"
    im = Image.open(io.BytesIO(r["image"])).convert("RGB")
    W, H = im.size
    big = im.copy()
    big.thumbnail((1100, 1700))
    big.save(portal / "l" / f"{sid}.jpg", quality=84)
    small = im.copy()
    small.thumbnail((260, 420))
    small.save(portal / "s" / f"{sid}.jpg", quality=80)
    rev = im.copy()
    rev.thumbnail((2000, 2000))
    rev.save(ev / "img" / f"{sid}.jpg", quality=88)
    odb = json.loads(r["odb"])
    sx, sy = big.size[0] / W, big.size[1] / H
    blocks = []
    for b in odb.get("layout_dets") or []:
        p = b.get("poly") or []
        blocks.append({"c": b.get("category_type"), "p": [round(v * (sx if i % 2 == 0 else sy), 1) for i, v in enumerate(p)],
                       "t": (b.get("text") or b.get("latex") or ("[table]" if b.get("html") else ""))[:400]})
    (portal / "gt" / f"{sid}.json").write_text(json.dumps({"w": big.size[0], "h": big.size[1], "blocks": blocks,
                                                           "md": (r["markdown"] or "")[:8000]}, ensure_ascii=False),
                                               encoding="utf-8")
    crops = []
    for k, (c, text) in enumerate(crops_of(odb, im, rng)):
        f = ev / "crop" / f"{sid}__{k}.jpg"
        c.save(f, quality=92)
        crops.append({"file": str(f), "text": text})
    meta = json.loads(r["meta"] or "{}")
    return {"id": sid, "wave": wave, "lane": "A" if wave.startswith("a") else "B", "lang": r["lang"],
            "type": r["doc_type"], "name": r["name"], "branch": r["branch"], "size": [W, H],
            "layout": meta.get("layout"), "n_blocks": len(blocks), "img": str(ev / "img" / f"{sid}.jpg"), "crops": crops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--portal", required=True, help="asset dir of the portal page (s/, l/, gt/ are written in it)")
    ap.add_argument("--eval", required=True, help="review inputs (img/, crop/, samples.jsonl)")
    ap.add_argument("--waves", default="a07,a16,a25,b07,b16,b25")
    ap.add_argument("--seed", type=int, default=1201)
    ap.add_argument("--only", default="", help="limit to these type__lang cells (test run)")
    ap.add_argument("--root-base", default=None, help="all waves under this root (v2: <J>/scale2m_v2)")
    ap.add_argument("--drops", default=None, help="drop_pages.jsonl: dropped pages are not sampled")
    ap.add_argument("--fallback", default="", help="lane waves to sample a cell from when a wave has no kept page "
                                                    "there, e.g. a26,b26 (v2 books)")
    a = ap.parse_args()
    global ROOT_BASE, DROPS
    ROOT_BASE = a.root_base
    if a.drops:
        DROPS = {(d["wave"], d["name"]) for d in map(json.loads, open(a.drops, encoding="utf-8"))}
    portal, ev = Path(a.portal), Path(a.eval)
    for d in (portal / "s", portal / "l", portal / "gt", ev / "img", ev / "crop"):
        d.mkdir(parents=True, exist_ok=True)
    only = {x for x in a.only.split(",") if x}
    jobs = []
    for wave in a.waves.split(","):
        by = {}
        for f in sorted((root_of(wave) / "shards").glob("*.parquet")):
            t, lg = f.stem.split("__")[:2]
            by.setdefault(f"{t}__{lg}", []).append(f)
        for lt, files in sorted(by.items()):
            if only and lt not in only:
                continue
            shard = random.Random(f"{a.seed}|{wave}|{lt}|shard").choice(files)
            jobs.append((wave, lt, shard, a.seed, portal, ev))
    print(f"jobs {len(jobs)}", flush=True)
    out = []
    with ThreadPoolExecutor(24) as ex:
        res = list(ex.map(one, jobs))
    fb = {w[0]: w for w in a.fallback.split(",") if w}
    for job, r in zip(jobs, res):
        if r is None and job[0][0] in fb:       # every page of the drawn shard dropped: draw from the lane's fallback wave
            w2, lt = fb[job[0][0]], job[1]
            files = sorted((root_of(w2) / "shards").glob(f"{lt}*.parquet"))
            for k in range(len(files)):
                f = files[random.Random(f"{a.seed}|{job[0]}|{lt}|fb|{k}").randrange(len(files))]
                r = one((w2, lt, f, f"{a.seed}|{job[0]}", portal, ev))
                if r is not None and r["id"] not in {x["id"] for x in out}:
                    r["sampled_for"] = job[0]
                    break
                r = None
        if r is not None:
            out.append(r)
    print(f"sampled {len(out)} of {len(jobs)} (fallback {sum(1 for r in out if r.get('sampled_for'))})", flush=True)
    out.sort(key=lambda r: (r["lane"], r["lang"], r["type"], r["wave"]))
    with open(ev / "samples.jsonl", "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    (portal / "samples.json").write_text(json.dumps([{k: r[k] for k in ("id", "wave", "lane", "lang", "type", "name",
                                                                         "branch", "size", "layout", "n_blocks")}
                                                      for r in out], ensure_ascii=False), encoding="utf-8")
    print(f"EVAL_SAMPLE_DONE {len(out)} crops {sum(len(r['crops']) for r in out)}", flush=True)


if __name__ == "__main__":
    main()
