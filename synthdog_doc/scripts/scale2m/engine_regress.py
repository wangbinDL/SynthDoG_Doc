"""Regression metrics of the page engine on a render directory (generate.py --format files --no-degrade: clean
images): per page and in total
  merged      annotated lines taller than 1.7x the median line of their text block (>= 3 lines)
  mismatch    text blocks whose line texts, joined, differ from the block text (whitespace, '-' and soft hyphens
              ignored): lines that lose or repeat text
  invisible   annotated lines whose crop has no ink (grey p99 - p1 < 12)
  overlap     line pairs of two different (not nested) text blocks that overlap (>= 30 % of the smaller box, half a
              line height), both inked
Compare two runs (old engine / fixed engine) on the same plan chunks:
  python3 engine_regress.py <dir> [<dir2>] [--examples <out dir>]
"""
import argparse
import json
import re
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_quantify import TEXT_CATS, bbox, inside  # noqa: E402

NORM = re.compile(r"[\s\-‐­]+")


def inked(grey, bb):
    H, W = grey.shape
    x0, y0, x1, y1 = max(0, int(bb[0])), max(0, int(bb[1])), min(W, int(round(bb[2]))), min(H, int(round(bb[3])))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    lo, hi = np.percentile(grey[y0:y1, x0:x1], [1, 99])
    return hi - lo >= 12


def page_metrics(jf):
    odb = json.loads(jf.read_text(encoding="utf-8"))
    img = jf.with_suffix(".jpg")
    grey = np.asarray(Image.open(img).convert("L")) if img.exists() else None
    m = Counter()
    ex = []
    blocks = [(bbox(b["poly"]), b) for b in odb.get("layout_dets") or [] if b.get("category_type") in TEXT_CATS and b.get("poly")]
    lines = []
    for bi, (bb, b) in enumerate(blocks):
        ls = [ln for ln in b.get("line_with_spans") or [] if (ln.get("text") or "").strip() and ln.get("poly")]
        m["blocks"] += 1
        m["lines"] += len(ls)
        boxes = [bbox(ln["poly"]) for ln in ls]
        hs = [x[3] - x[1] for x in boxes]
        med = statistics.median(hs) if len(hs) >= 3 else 0
        for ln, x, h in zip(ls, boxes, hs):
            if med and h > 1.7 * med:
                m["merged"] += 1
                ex.append(("merged", ln["text"][:120]))
            if grey is not None and inked(grey, x) is False:
                m["invisible"] += 1
                ex.append(("invisible", ln["text"][:120]))
            lines.append((bi, x))
        txt = b.get("text") or ""
        if ls and "$" not in txt and "<" not in txt:
            a, c = NORM.sub("", "".join(ln["text"] for ln in ls)), NORM.sub("", txt)
            if a != c:
                m["mismatch"] += 1
                ex.append(("mismatch", f"LINES {' | '.join(ln['text'] for ln in ls)[:200]} || BLOCK {txt[:200]}"))
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            (bi, a), (bj, b) = lines[i], lines[j]
            if bi == bj:
                continue
            A, B = blocks[bi][0], blocks[bj][0]
            if inside(A, B) >= 0.9 or inside(B, A) >= 0.9:
                continue
            iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if iw > 0 and ih > 0 and iw * ih >= 0.3 * area and ih >= 0.5 * min(a[3] - a[1], b[3] - b[1]):
                if grey is None or (inked(grey, a) and inked(grey, b)):
                    m["overlap"] += 1
                    ex.append(("overlap", f"{blocks[bi][1].get('category_type')} x {blocks[bj][1].get('category_type')}"))
    return m, ex


def run(d, procs=32):
    tot, per_type, exs = Counter(), {}, []
    files = [jf for jf in sorted(Path(d).glob("*.json")) if not jf.name.endswith(".meta.json")]
    with ProcessPoolExecutor(procs) as ex:
        res = list(ex.map(page_metrics, files, chunksize=16))
    for jf, (m, ex) in zip(files, res):
        t = jf.name.split("__")[0]
        per_type.setdefault(t, Counter()).update(m)
        per_type[t]["pages"] += 1
        tot.update(m)
        tot["pages"] += 1
        exs += [(jf.stem, k, v) for k, v in ex]
    return tot, per_type, exs


def line_boxes(jf):
    odb = json.loads(jf.read_text(encoding="utf-8"))
    out = {}
    for b in odb.get("layout_dets") or []:
        for ln in b.get("line_with_spans") or []:
            if ln.get("poly") and (ln.get("text") or "").strip():
                out.setdefault(ln["text"], []).append(bbox(ln["poly"]))
    return out


def compare_page(args):
    """Lines with the same text on the same page whose new box is much narrower / shorter than the old one."""
    fa, fb = args
    a, b = line_boxes(fa), line_boxes(fb)
    n = shrunk = 0
    ex = []
    for t, boxes in b.items():
        if t not in a or len(a[t]) != len(boxes):
            continue
        for x, y in zip(sorted(a[t]), sorted(boxes)):
            n += 1
            wa, wb, ha, hb = x[2] - x[0], y[2] - y[0], x[3] - x[1], y[3] - y[1]
            if wb < 0.8 * wa or hb < 0.7 * ha:
                shrunk += 1
                ex.append(f"{fb.stem}: '{t[:60]}' old {wa:.0f}x{ha:.0f} new {wb:.0f}x{hb:.0f}")
    return n, shrunk, ex


def compare(da, db, show):
    files = [(fa, Path(db) / fa.name) for fa in sorted(Path(da).glob("*.json"))
             if not fa.name.endswith(".meta.json") and (Path(db) / fa.name).exists()]
    with ProcessPoolExecutor(32) as ex:
        res = list(ex.map(compare_page, files, chunksize=16))
    n = sum(r[0] for r in res)
    s = sum(r[1] for r in res)
    print(f"== compare {da} -> {db}: same-text lines {n}, new box much smaller {s}")
    for e in [e for r in res for e in r[2]][:show]:
        print("   [shrunk]", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--show", type=int, default=6, help="examples per kind")
    ap.add_argument("--compare", action="store_true", help="two dirs: also list same-text lines whose box shrank")
    a = ap.parse_args()
    if a.compare and len(a.dirs) == 2:
        compare(a.dirs[0], a.dirs[1], a.show)
    for d in a.dirs:
        tot, per_type, exs = run(d)
        print(f"== {d}: pages {tot['pages']} lines {tot['lines']} merged {tot['merged']} mismatch-blocks "
              f"{tot['mismatch']} / {tot['blocks']} invisible {tot['invisible']} overlap {tot['overlap']}")
        for t, c in sorted(per_type.items()):
            print(f"   {t:14s} pages {c['pages']:3d} lines {c['lines']:5d} merged {c['merged']:4d} mismatch {c['mismatch']:3d} "
                  f"invisible {c['invisible']:3d} overlap {c['overlap']:3d}")
        shown = Counter()
        for name, k, v in exs:
            if shown[k] < a.show:
                shown[k] += 1
                print(f"   [{k}] {name}: {v}")


if __name__ == "__main__":
    main()
