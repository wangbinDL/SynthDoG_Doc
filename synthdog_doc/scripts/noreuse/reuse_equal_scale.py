"""Repeated-paragraph share of the 200k run at the pilot's scale: only the first <n> jobs of every language x type
(names <type>__<lang>__v7__<idx>, idx < n), scanned with verify_noreuse.py's rule (body blocks >= 40 characters,
digits folded, a fingerprint printed on more than one page of the same language counts as repeated).

  python3 reuse_equal_scale.py --roots <g1>,<g2>,... --n 111 --out reuse_prod200k_111.json --procs 30
"""
import argparse
import collections
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_noreuse import BODY_SKIP, fp, norm  # noqa: E402

N = 111


def scan(path):
    out = []
    for r in pq.read_table(path, columns=["name", "doc_type", "lang", "odb"]).to_pylist():
        if int(r["name"].rsplit("__", 1)[-1]) >= N:
            continue
        odb = json.loads(r["odb"])
        hs = set()
        for b in odb["layout_dets"]:
            if b["category_type"] in BODY_SKIP:
                continue
            t = norm(b.get("text") or "")
            if len(t) >= 40:
                hs.add(fp(t))
        out.append((r["name"], r["doc_type"], r["lang"], sorted(hs)))
    return out


def main():
    global N
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", required=True)
    ap.add_argument("--n", type=int, default=111)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=30)
    a = ap.parse_args()
    N = a.n
    files = sorted(f for r in a.roots.split(",") for f in glob.glob(f"{r}/shards/*.parquet"))
    pages = []
    with ProcessPoolExecutor(a.procs) as ex:
        for res in ex.map(scan, files, chunksize=8):
            pages += res
    where = collections.defaultdict(set)
    for i, (_, _, lang, hs) in enumerate(pages):
        for h in hs:
            where[(lang, h)].add(i)
    cells = collections.defaultdict(collections.Counter)
    for i, (_, t, lang, hs) in enumerate(pages):
        c = cells[t]
        c["pages"] += 1
        c["paras"] += len(hs)
        c["dup_paras"] += sum(1 for h in hs if len(where[(lang, h)]) > 1)
    tot = collections.Counter()
    for c in cells.values():
        tot.update(c)
    rep = {"n_per_cell": N, "shards": len(files), "pages": len(pages),
           "by_type": {t: dict(c, dup_para_share=round(c["dup_paras"] / max(1, c["paras"]), 4)) for t, c in sorted(cells.items())},
           "total": dict(tot, dup_para_share=round(tot["dup_paras"] / max(1, tot["paras"]), 4))}
    Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps(rep["total"]), json.dumps({t: v["dup_para_share"] for t, v in rep["by_type"].items()}))
    print("EQUAL_SCALE_DONE", flush=True)


if __name__ == "__main__":
    main()
