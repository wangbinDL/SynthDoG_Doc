"""Canary of the v2 re-render: the same chunks rendered by v1 (scale2m_full*/<W>/shards) and by the fixed engine
(scale2m_v2/_render/<W>/shards), every page of each shard: merged lines, invisible lines, text over text (as
eval_quantify.py / eval_overlap.py measure them), page counts and render errors.
  python3 rerender_canary.py --waves a07,a16,b07 [--out <json>]
"""
import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_overlap as O  # noqa: E402
import eval_quantify as Q  # noqa: E402

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")


def v1_root(w):
    return J / ("scale2m_fullA" if w.startswith("a") else "scale2m_fullB" if w.startswith("b") else
                "scale2m_canary" if w in ("w03", "w04", "w05") else "scale2m_rehearsal") / w


def one(args):
    label, w, f = args
    n = pq.ParquetFile(str(f)).metadata.num_rows
    q = Q.scan_shard((w, f.stem, f, n, 1))
    o = O.scan_shard((w, f.stem, f, n, 1))
    c = Counter()
    for p in q:
        c["pages"] += 1
        c["lines"] += p["lines"]
        for k in ("merged", "invisible"):
            c[k] += p[k]
            c[f"pages_{k}"] += p[k] > 0
    for p in o:
        c["overlap_pairs"] += p["pairs"]
        c["pages_overlap"] += p["pairs"] > 0
    return label, w, f.stem, dict(c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    jobs = []
    for w in a.waves.split(","):
        new = sorted((Path(os.environ.get("V2ROOT") or J / "scale2m_v2") / "_render" / w / "shards").glob("*.parquet"))
        for f in new:
            jobs += [("v2", w, f), ("v1", w, v1_root(w) / "shards" / f.name)]
    res = {}
    with ProcessPoolExecutor(48) as ex:
        for label, w, tag, c in ex.map(one, jobs):
            res.setdefault(f"{w}/{tag}", {})[label] = c
    tot = {"v1": Counter(), "v2": Counter()}
    for k, v in sorted(res.items()):
        for label in ("v1", "v2"):
            tot[label].update(v.get(label, {}))
        a1, a2 = v.get("v1", {}), v.get("v2", {})
        print(f"{k:32s} pages {a1.get('pages', 0):3d}->{a2.get('pages', 0):3d} merged {a1.get('merged', 0):4d}->{a2.get('merged', 0):4d} "
              f"invisible {a1.get('invisible', 0):3d}->{a2.get('invisible', 0):3d} overlap {a1.get('overlap_pairs', 0):3d}->"
              f"{a2.get('overlap_pairs', 0):3d}", flush=True)
    for label in ("v1", "v2"):
        print(f"TOTAL {label} {dict(tot[label])}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("RERENDER_CANARY_DONE", flush=True)


if __name__ == "__main__":
    main()
