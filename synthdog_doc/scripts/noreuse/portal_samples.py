"""Portal assets for the no-reuse pilot: for each document type, the consecutive pages of one document (a "strip")
in 3 languages, plus one page per language x type; thumbnails (s/, 150 px wide) and large views (l/, 900 px) are
written under <portal>/p2/noreuse/, and a JSON index next to them.

  python3 portal_samples.py --root <render root> --portal /data/synthdog-doc/portal
"""
import argparse
import collections
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

STRIP_LANGS = {"paper_single": ["en", "zh-Hans", "ar"], "paper_double": ["ja", "hi", "ru"], "exam": ["vi", "fa", "de"],
               "ppt": ["ko", "es", "th"], "report": ["zh-Hant", "pt", "ur"], "textbook": ["id", "bn", "tr"],
               "magazine": ["fr", "it", "ar"], "newspaper": ["hi", "ja", "es"], "book": ["ru", "zh-Hans", "fa"]}


def save(img_bytes, dst_s, dst_l):
    im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    big = im.copy()
    big.thumbnail((900, 1800))
    big.save(dst_l, quality=82)
    im.thumbnail((300, 600))
    im.save(dst_s, quality=80)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--portal", required=True)
    a = ap.parse_args()
    out = Path(a.portal) / "p2" / "noreuse"
    (out / "s").mkdir(parents=True, exist_ok=True)
    (out / "l").mkdir(parents=True, exist_ok=True)
    rng = random.Random(1129)
    strips, grid = [], []
    langs = sorted({p.stem.split("__")[1] for p in Path(a.root, "shards").glob("*.parquet")})
    for t, sl in STRIP_LANGS.items():
        for lg in langs:
            tbl = pq.read_table(Path(a.root, "shards", f"{t}__{lg}__c00.parquet"),
                                columns=["name", "image", "meta"]).to_pylist()
            by_doc = collections.defaultdict(list)
            for r in tbl:
                st = json.loads(r["meta"]).get("stream") or {}
                by_doc[st.get("doc")].append((st.get("page", 0), r))
            if lg in sl:
                # the longest document (newspaper / magazine pages: the first 4 pages of the shard)
                if t in ("newspaper",):
                    pages = [r for _, r in sorted(((i, r) for i, r in enumerate(tbl)), key=lambda x: x[0])][:4]
                else:
                    doc = max((d for d in by_doc if d and d.startswith("d")), key=lambda d: len(by_doc[d]))
                    pages = [r for _, r in sorted(by_doc[doc], key=lambda x: x[0])][:6]
                items = []
                for r in pages:
                    save(r["image"], out / "s" / f"{r['name']}.jpg", out / "l" / f"{r['name']}.jpg")
                    st = json.loads(r["meta"]).get("stream") or {}
                    items.append({"name": r["name"], "page": st.get("page"), "tail_in": bool(st.get("tail_in"))})
                strips.append({"doc_type": t, "lang": lg, "pages": items})
            r = rng.choice(tbl)
            save(r["image"], out / "s" / f"{r['name']}.jpg", out / "l" / f"{r['name']}.jpg")
            grid.append({"doc_type": t, "lang": lg, "name": r["name"]})
    (out / "index.json").write_text(json.dumps({"strips": strips, "grid": grid}, ensure_ascii=False, indent=1))
    print("strips", len(strips), "grid", len(grid))
    print("PORTAL_SAMPLES_DONE", flush=True)


if __name__ == "__main__":
    main()
