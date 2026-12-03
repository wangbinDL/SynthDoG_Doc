"""Text drawn over other text: annotated lines of two different (not nested) text blocks whose boxes overlap, on the
same sampled pages as eval_quantify.py (one shard per language x type in each given wave, up to --pages pages).
A pair counts when the intersection is >= 30 % of the smaller line box, the vertical overlap is >= 50 % of the
smaller line height and both lines have ink. Photo pages are skipped (perspective quads overlap without any
collision). For every type x language, example crops of the two lines' union go to <out>/ex/; writes
<out>/overlap.json.  Runs on a worker (JFS):  python3 eval_overlap.py --out <dir> [--pages 20]
"""
import argparse
import io
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_quantify import J, TEXT_CATS, bbox, crop_jpeg, inside  # noqa: E402


def inked(grey, bb):
    H, W = grey.shape
    x0, y0, x1, y1 = max(0, int(bb[0])), max(0, int(bb[1])), min(W, int(round(bb[2]))), min(H, int(round(bb[3])))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return False
    lo, hi = np.percentile(grey[y0:y1, x0:x1], [1, 99])
    return hi - lo >= 12


_DROPS = set()


def _set_drops(d):
    global _DROPS
    _DROPS = d


def scan_shard(job):
    wave, cell, shard, npages, seed = job
    rng = random.Random(f"{seed}|{wave}|{cell}")
    rows = pq.read_table(str(shard), columns=["name", "doc_type", "lang", "branch", "image", "odb"]).to_pylist()
    rows = [r for r in rows if (wave, r["name"]) not in _DROPS]
    rng.shuffle(rows)
    out = []
    for r in rows[:npages]:
        if r["branch"] == "photo":
            continue
        odb = json.loads(r["odb"])
        blocks = [(bbox(b["poly"]), b) for b in odb.get("layout_dets") or []
                  if b.get("category_type") in TEXT_CATS and b.get("poly")]
        lines = []
        for bi, (bb_blk, b) in enumerate(blocks):
            for ln in b.get("line_with_spans") or []:
                if (ln.get("text") or "").strip() and ln.get("poly"):
                    lines.append((bi, bbox(ln["poly"]), ln["text"], b.get("category_type")))
        rec = {"wave": wave, "name": r["name"], "type": r["doc_type"], "lang": r["lang"], "branch": r["branch"],
               "lines": len(lines), "pairs": 0, "lines_hit": 0, "ex": None}
        if not lines:
            out.append(rec)
            continue
        grey = rgb = None
        hit = set()
        for i in range(len(lines)):
            bi, a, ta, ca = lines[i]
            for j in range(i + 1, len(lines)):
                bj, b, tb, cb = lines[j]
                if bi == bj:
                    continue
                A, B = blocks[bi][0], blocks[bj][0]
                if inside(A, B) >= 0.9 or inside(B, A) >= 0.9:
                    continue
                iw = min(a[2], b[2]) - max(a[0], b[0])
                ih = min(a[3], b[3]) - max(a[1], b[1])
                if iw <= 0 or ih <= 0:
                    continue
                area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
                if iw * ih < 0.3 * area or ih < 0.5 * min(a[3] - a[1], b[3] - b[1]):
                    continue
                if grey is None:
                    img = Image.open(io.BytesIO(r["image"])).convert("RGB")
                    rgb, grey = np.asarray(img), np.asarray(img.convert("L"))
                if not (inked(grey, a) and inked(grey, b)):
                    continue
                rec["pairs"] += 1
                hit.update((i, j))
                if rec["ex"] is None:
                    u = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                    rec["ex"] = {"jpg": crop_jpeg(rgb, u, pad=24), "a": [ca, ta[:200]], "b": [cb, tb[:200]]}
        rec["lines_hit"] = len(hit)
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--waves", default="a07,a16,a25,b07,b16,b25")
    ap.add_argument("--pages", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1202)     # same pages as eval_quantify.py
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--root-base", default=None, help="all waves under this root (v2: <J>/scale2m_v2)")
    ap.add_argument("--drops", default=None, help="drop_pages.jsonl: dropped pages are not scanned")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "ex").mkdir(parents=True, exist_ok=True)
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
    pages = []
    drops = set()
    if a.drops:
        drops = {(d["wave"], d["name"]) for d in map(json.loads, open(a.drops, encoding="utf-8"))}
    with ProcessPoolExecutor(a.procs, initializer=_set_drops, initargs=(drops,)) as ex:
        for recs in ex.map(scan_shard, jobs):
            pages += recs
    agg = defaultdict(Counter)
    examples = []
    shown = Counter()
    for p in pages:
        for key in (f"type|{p['type']}", f"lang|{p['lang']}", f"branch|{p['branch']}", f"cell|{p['type']}|{p['lang']}", "all"):
            c = agg[key]
            c["pages"] += 1
            c["lines"] += p["lines"]
            c["lines_hit"] += p["lines_hit"]
            c["pages_hit"] += p["pairs"] > 0
        if p["ex"] and shown[p["type"]] < 6:
            shown[p["type"]] += 1
            f = out / "ex" / f"overlap__{p['wave']}__{p['name']}.jpg"
            f.write_bytes(p["ex"]["jpg"])
            examples.append({"wave": p["wave"], "name": p["name"], "type": p["type"], "lang": p["lang"],
                             "branch": p["branch"], "a": p["ex"]["a"], "b": p["ex"]["b"], "file": str(f)})
    res = {"pages_scanned": len(pages), "counts": {k: dict(v) for k, v in sorted(agg.items())}, "examples": examples}
    (out / "overlap.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    c = agg["all"]
    print(f"OVERLAP pages {c['pages']} hit {c['pages_hit']} ({100 * c['pages_hit'] / max(1, c['pages']):.2f}%) "
          f"lines {c['lines']} hit {c['lines_hit']}", flush=True)
    for k in sorted(x for x in agg if x.startswith(("type|", "branch|", "lang|"))):
        c = agg[k]
        print(f"  {k} pages {c['pages']} hit {c['pages_hit']} ({100 * c['pages_hit'] / max(1, c['pages']):.1f}%)", flush=True)
    print("EVAL_OVERLAP_DONE", flush=True)


if __name__ == "__main__":
    main()
