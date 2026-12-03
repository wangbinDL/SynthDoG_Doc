"""Drop list for items printed twice in the v2 dataset (dups_<lane>.json of verify_noreuse --dups-out): the v2 re-render
of a wave can print a pack / story that v1 had left unprinted there and carried into a later wave, which printed it.
For every duplicated item the occurrence in the latest wave (v1's print after the carry) is kept and the pages of the
earlier occurrences are dropped ('printed_twice_after_rerender'). Story pages are named in the report; pack units
(chunk, doc) are expanded to their pages from the wave's shard. Runs on a worker (JFS).
  python3 dup_drops.py --dups <dups_a26.json>,<dups_b27.json> --out <drops.jsonl>
"""
import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")
BEFORE = ["w01", "w02", "w03", "w04", "w05"]


def wave_of(tag, lane):
    i = int(tag)
    return BEFORE[i] if i < 5 else f"{lane}{i + 1:02d}"      # tag 5 = wave 06


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dups", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    drops = {}
    for f in a.dups.split(","):
        lane = Path(f).stem.split("_")[1][0]                  # dups_a26 -> a
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for s in d["stories"]:
            occ = sorted(s["pages"], key=lambda x: int(x.split(":")[0]))
            for x in occ[:-1]:
                tag, name = x.split(":", 1)
                drops[(wave_of(tag, lane), name)] = "printed_twice_after_rerender"
        for p in d["packs"]:
            units = sorted(p["units"], key=lambda u: int(u[0].split(":")[0]))
            for chunk, doc in units[:-1]:
                tag, tag_chunk = chunk.split(":", 1)
                w = wave_of(tag, lane)
                shard = J / "scale2m_v2" / w / "shards" / f"{tag_chunk}.parquet"
                for r in pq.read_table(str(shard), columns=["name", "meta"]).to_pylist():
                    if (json.loads(r["meta"]).get("stream") or {}).get("doc") == doc:
                        drops[(w, r["name"])] = "printed_twice_after_rerender"
    with open(a.out, "w", encoding="utf-8") as fh:
        for (w, n), why in sorted(drops.items()):
            fh.write(json.dumps({"wave": w, "name": n, "reasons": [why]}, ensure_ascii=False) + "\n")
    by = {}
    for (w, n) in drops:
        by[w] = by.get(w, 0) + 1
    print(f"DUP_DROPS {len(drops)} pages by wave {dict(sorted(by.items()))}", flush=True)


if __name__ == "__main__":
    main()
