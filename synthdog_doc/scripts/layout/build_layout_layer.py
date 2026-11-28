"""Build the MinerU-22 layout layer for the production parquet shards (no images copied; join on `name`).

For every page: the renderer's exact boxes in MinerU2.5-Pro's 22-type box system (mode D: MinerU's own layout
prediction on the same page only names / groups exact boxes), the layout-task answer in tag-sequence v3, and
MinerU2.5-Pro's raw layout prediction kept as the intermediate detector boxes.

  python3 build_layout_layer.py --shards shards.txt --mineru-root /mnt/.../prod200k_layout/mineru_layout \
      --out-root /mnt/.../prod200k_layout/layer --procs 32
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import to_mineru22 as T  # noqa: E402

VERSION = "sdd-layout-mineru22-v1"
NORM = {"list_item": "text", "equation_block": "equation", "doc_title": "title", "paragraph_title": "title",
        "formula_number": None, "inline_formula": None, "unknown": "image"}
SCHEMA = pa.schema([
    ("name", pa.string()), ("lang", pa.string()), ("doc_type", pa.string()), ("branch", pa.string()),
    ("width", pa.int32()), ("height", pa.int32()),
    ("layout_blocks", pa.string()), ("layout_tagseq", pa.string()),
    ("mineru_layout", pa.string()), ("mineru_status", pa.string()),
    ("n_blocks", pa.int32()), ("n_from_mineru_type", pa.int32()), ("n_list", pa.int32()),
    ("mineru_agree_f1", pa.float32()), ("mineru_degraded", pa.bool_()), ("n_dropped_offpage", pa.int32()),
    ("n_partly_offpage", pa.int32()),
    ("image_sha256", pa.string()),
    ("src_shard", pa.string()), ("version", pa.string()),
])


def norm_mineru(blocks):
    out = []
    for b in blocks or []:
        t = NORM.get(b["type"], b["type"])
        if t is None:
            continue
        out.append({"type": t, "bbox": [round(float(v), 4) for v in b["bbox"]], "angle": b.get("angle") or 0,
                    "order": b.get("order")})
    return out


def f1_agree(a, b):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if not a or not b:
        return 0.0
    A = np.array([x["bbox"] for x in a], float)
    B = np.array([x["bbox"] for x in b], float)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0])
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ua = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    ub = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    iou = inter / np.maximum(ua[:, None] + ub[None, :] - inter, 1e-12)
    r, c = linear_sum_assignment(-iou)
    tp = sum(1 for i, j in zip(r, c) if iou[i, j] >= 0.5 and a[i]["type"] == b[j]["type"])
    return 2 * tp / (len(a) + len(b))


def partly_offpage(odb):
    """ODB blocks with more than 10 % of their box outside the image (text partly cut off by the photo warp)."""
    W, H = odb["page_info"]["width"], odb["page_info"]["height"]
    n = 0
    for d in odb["layout_dets"]:
        x1, y1, x2, y2 = T.poly_box(d["poly"])
        area = max(x2 - x1, 1e-9) * max(y2 - y1, 1e-9)
        ix = max(0.0, min(x2, W) - max(x1, 0.0)) * max(0.0, min(y2, H) - max(y1, 0.0))
        n += ix < 0.9 * area
    return n


def one_shard(args):
    sp, mineru_root, out_root, pad = args
    p = Path(sp)
    group = p.parent.parent.name
    op = Path(out_root) / group / (p.stem + ".parquet")
    if op.exists():
        return {"shard": sp, "skipped": True}
    mp = Path(mineru_root) / group / (p.stem + ".jsonl")
    mineru = {}
    if mp.exists():
        for line in open(mp, encoding="utf-8"):
            r = json.loads(line)
            mineru[r.get("record_id")] = r
    t = pq.read_table(sp, columns=["name", "lang", "doc_type", "branch", "width", "height", "odb", "image"])
    rows = []
    miss = 0
    for rec in t.to_pylist():
        mr = mineru.get(rec["name"])
        mblocks = norm_mineru(mr.get("blocks")) if mr and mr.get("status") in ("ok", "empty") else None
        if mblocks is None:
            miss += 1
        odb = json.loads(rec["odb"])
        st = {}
        blocks = T.convert(odb, mblocks, pad_lh=pad, stats=st)
        agree = round(f1_agree(blocks, mblocks), 4) if mblocks else None
        rows.append({
            "name": rec["name"], "lang": rec["lang"], "doc_type": rec["doc_type"], "branch": rec["branch"],
            "width": rec["width"], "height": rec["height"],
            "layout_blocks": json.dumps(blocks, ensure_ascii=False), "layout_tagseq": T.tagseq(blocks),
            "mineru_layout": json.dumps(mblocks, ensure_ascii=False) if mblocks is not None else None,
            "mineru_status": (mr or {}).get("status", "missing"),
            "n_blocks": len(blocks), "n_from_mineru_type": sum(1 for b in blocks if b["src"] != "gt"),
            "n_list": sum(1 for b in blocks if b["type"] == "list"),
            "mineru_agree_f1": agree,
            # MinerU's own prediction disagrees strongly with the exact boxes (RTL line splitting, inline-math lines
            # read as equations ...): do not train on mineru_layout for such pages
            "mineru_degraded": None if agree is None else agree < 0.7,
            "n_dropped_offpage": st.get("dropped_offpage", 0),
            "n_partly_offpage": partly_offpage(odb),
            "image_sha256": hashlib.sha256(rec["image"]).hexdigest(), "src_shard": sp,
            "version": VERSION,
        })
    op.parent.mkdir(parents=True, exist_ok=True)
    tmp = op.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), tmp, compression="zstd")
    os.replace(tmp, op)
    return {"shard": sp, "rows": len(rows), "mineru_missing": miss,
            "dropped_offpage": sum(r["n_dropped_offpage"] for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", required=True)
    ap.add_argument("--mineru-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--pad-lh", type=float, default=0.0, help="optional MinerU-style side padding (crop augmentation)")
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    shards = [x.strip() for x in open(a.shards, encoding="utf-8") if x.strip()]
    t0 = time.time()
    tot = {"rows": 0, "mineru_missing": 0, "skipped": 0, "shards": 0, "dropped_offpage": 0}
    with ProcessPoolExecutor(a.procs) as ex:
        for i, r in enumerate(ex.map(one_shard, [(s, a.mineru_root, a.out_root, a.pad_lh) for s in shards],
                                     chunksize=4), 1):
            tot["shards"] += 1
            tot["skipped"] += int(bool(r.get("skipped")))
            tot["rows"] += r.get("rows", 0)
            tot["mineru_missing"] += r.get("mineru_missing", 0)
            tot["dropped_offpage"] += r.get("dropped_offpage", 0)
            if i % 500 == 0:
                print(f"  {i}/{len(shards)} {tot} {time.time() - t0:.0f}s", flush=True)
    print("LAYER_DONE", json.dumps(tot), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
