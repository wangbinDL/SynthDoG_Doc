"""PP-DocLayoutV3 boxes for a manifest of page images, via the ocr-serve layout service (POST /layout).

Writes one JSON line per page: record_id, width, height, boxes=[{label, score, box:[x1,y1,x2,y2] px}].
Resumable: pages already in --out with status ok are skipped.

  python3 pp_layout_client.py --manifest syn.jsonl --out pp_syn.jsonl --url http://127.0.0.1:30010 --workers 16
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:30010")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    rows = [json.loads(x) for x in open(a.manifest, encoding="utf-8")]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "ok":
                done.add(r["record_id"])
    todo = [r for r in rows if r["record_id"] not in done]
    print(f"[pp] todo {len(todo)} / {len(rows)}", flush=True)
    cli = httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0),
                       limits=httpx.Limits(max_connections=64, max_keepalive_connections=32))

    def one(r):
        rec = {"record_id": r["record_id"], "image": r["image"]}
        t0 = time.time()
        try:
            with Image.open(r["image"]) as im:
                w, h = im.size
            for attempt in range(4):
                try:
                    resp = cli.post(a.url.rstrip("/") + "/layout", json={"image_path": r["image"]})
                    resp.raise_for_status()
                    data = resp.json()
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(2 ** attempt)
            sw = float(data.get("width") or w)
            sh = float(data.get("height") or h)
            fx, fy = w / sw, h / sh
            boxes = []
            for b in data.get("boxes") or []:
                x1, y1, x2, y2 = (float(v) for v in b["coordinate"])
                boxes.append({"label": b.get("label"), "score": round(float(b.get("score", 0)), 4),
                              "box": [round(min(x1, x2) * fx, 1), round(min(y1, y2) * fy, 1),
                                      round(max(x1, x2) * fx, 1), round(max(y1, y2) * fy, 1)]})
            rec.update(width=w, height=h, boxes=boxes, status="ok")
        except Exception as e:  # noqa: BLE001
            rec.update(status="error", error=f"{type(e).__name__}: {e}"[:500])
        rec["sec"] = round(time.time() - t0, 3)
        return rec

    n = 0
    with open(a.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if n % 200 == 0:
                print(f"[pp] {n}/{len(todo)}", flush=True)
    print(f"[pp] done {n}", flush=True)


if __name__ == "__main__":
    main()
