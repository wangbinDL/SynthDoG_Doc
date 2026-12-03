"""MinerU2.5-Pro over the production parquet shards (image bytes inside), one JSONL per shard, via the same
ocr_serve adapter that produced the real-data layout labels.

  python3 -u mineru_prod.py --shards shards_part0.txt --out-root /mnt/.../prod200k_layout/mineru_layout \
      --task layout --url http://127.0.0.1:30000 --concurrency 48

Each output line = ocr_serve Record (record_id = page name, blocks with type / bbox in [0,1] / angle / order).
A shard file is written atomically (tmp + rename) only when all its pages are back, so a rerun skips finished
shards and redoes partial ones.
"""
import argparse
import io
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", default=None, help="text file: one parquet shard path per line")
    ap.add_argument("--glob", default=None, help="alternative to --shards, e.g. '/mnt/.../prod200k/g*/shards/*.parquet'")
    ap.add_argument("--part", default="0/1", help="k/N: this process takes shards k, k+N, k+2N, ... (sorted)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--task", choices=("layout", "markdown"), default="layout")
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--inflight-shards", type=int, default=12)
    a = ap.parse_args()
    from ocr_serve.adapters import load_adapter
    from ocr_serve.models import get_model
    adapter = load_adapter(get_model("mineru"), a.url, timeout=600, max_retries=3, concurrency=a.concurrency)
    if a.glob:
        import glob as _g
        shards = sorted(_g.glob(a.glob))
    else:
        shards = [x.strip() for x in open(a.shards, encoding="utf-8") if x.strip()]
    k, n = (int(v) for v in a.part.split("/"))
    shards = shards[k::n]

    def out_path(sp):
        p = Path(sp)
        return Path(a.out_root) / p.parent.parent.name / (p.stem + ".jsonl")   # <group>/<shard>.jsonl

    todo = [s for s in shards if not out_path(s).exists()]
    print(f"[mineru_prod] task={a.task} shards {len(shards)} todo {len(todo)}", flush=True)

    def one(name, data):
        img = Image.open(io.BytesIO(data)).convert("RGB")
        rec = adapter.run(record_id=name, task=a.task, image=img)
        d = json.loads(rec.to_json())
        d["src_width"], d["src_height"] = img.width, img.height
        return d

    pool = ThreadPoolExecutor(a.concurrency)
    inflight = {}      # shard -> list of futures
    it = iter(todo)
    done_pages = done_shards = 0
    t0 = time.time()
    status = {}

    def feed():
        while len(inflight) < a.inflight_shards:
            sp = next(it, None)
            if sp is None:
                return
            t = pq.read_table(sp, columns=["name", "image"])
            names, imgs = t.column("name").to_pylist(), t.column("image").to_pylist()
            inflight[sp] = [pool.submit(one, n, b) for n, b in zip(names, imgs)]

    feed()
    while inflight:
        futs = [f for fs in inflight.values() for f in fs]
        wait(futs, return_when=FIRST_COMPLETED)
        for sp in [s for s, fs in inflight.items() if all(f.done() for f in fs)]:
            rows = []
            for f in inflight.pop(sp):
                try:
                    rows.append(f.result())
                except Exception as e:  # noqa: BLE001  adapter already turns model errors into records
                    rows.append({"status": "error", "error": f"{type(e).__name__}: {e}"[:500]})
            for r in rows:
                status[r.get("status")] = status.get(r.get("status"), 0) + 1
            op = out_path(sp)
            op.parent.mkdir(parents=True, exist_ok=True)
            tmp = op.with_suffix(".jsonl.tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, op)
            done_pages += len(rows)
            done_shards += 1
            if done_shards % 20 == 0:
                el = time.time() - t0
                print(f"  shards {done_shards}/{len(todo)} pages {done_pages} {done_pages / el:.2f} p/s {status}",
                      flush=True)
        feed()
    pool.shutdown()
    print(f"MINERU_PROD_DONE shards={done_shards} pages={done_pages} status={status} sec={time.time() - t0:.0f}",
          flush=True)
    sys.exit(0 if status.get("ok", 0) else 4)


if __name__ == "__main__":
    main()
