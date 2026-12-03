"""Acceptance check of the MinerU-22 layout layer against the production parquet shards.

Gates (any failure -> exit 3): every source page has exactly one layer row (key difference and duplicates = 0);
every tag sequence parses with the team's own parser (docparse.evaluate.tagseq.parse_tagseq) into the same blocks;
types within the MinerU vocabulary (vocab_mineru.json allowed, none forbidden); coordinates in 0..1000 with x1<x2,
y1<y2; order is a permutation; MinerU raw prediction present for >= 99.5 % of pages.

  python3 verify_layer.py --src-glob '/mnt/.../prod200k/g*/shards/*.parquet' --layer-root /mnt/.../layer \
      --out /data/synthdog-doc/layoutbox-1129/results/layer_verify.json
"""
import argparse
import collections
import glob
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, "/data/code/step-dataloop/pipeline-docparse/src")
from docparse.evaluate.tagseq import parse_tagseq  # noqa: E402

VOCAB = json.load(open("/data/run2-1020/mat/vocab_mineru.json", encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-glob", required=True)
    ap.add_argument("--layer-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-out", default=None, help="jsonl with 200 random rows for overlays")
    a = ap.parse_args()
    allowed, forbidden = set(VOCAB["allowed"]), set(VOCAB["forbidden"])
    src_names = collections.Counter()
    for f in sorted(glob.glob(a.src_glob)):
        src_names.update(pq.read_table(f, columns=["name"]).column("name").to_pylist())
    layer_names = collections.Counter()
    bad = collections.Counter()
    types = collections.Counter()
    mtypes = collections.Counter()
    by_src = collections.Counter()
    agree = collections.defaultdict(list)
    n_rows = n_mineru = 0
    tlen = []
    degraded = collections.Counter()
    sample = []
    rng = random.Random(20261129)
    for f in sorted(glob.glob(str(Path(a.layer_root) / "*" / "*.parquet"))):
        t = pq.read_table(f).to_pylist()
        for r in t:
            n_rows += 1
            layer_names[r["name"]] += 1
            blocks = json.loads(r["layout_blocks"])
            parsed, _stats = parse_tagseq(r["layout_tagseq"])
            tlen.append(len(r["layout_tagseq"]))
            if _stats["chars_unparsed"]:
                bad["tagseq_unparsed_chars"] += 1
            if r.get("mineru_degraded"):
                degraded[r["lang"]] += 1
            if len(parsed) != len(blocks):
                bad["tagseq_block_count_mismatch"] += 1
            for b, p in zip(sorted(blocks, key=lambda b: b["order"]), parsed):
                if p.get("type") != b["type"]:
                    bad["tagseq_type_mismatch"] += 1
                    break
            orders = sorted(b["order"] for b in blocks)
            if orders != list(range(len(blocks))):
                bad["order_not_permutation"] += 1
            for b in blocks:
                types[b["type"]] += 1
                by_src[b["src"]] += 1
                if b["type"] in forbidden or b["type"] not in allowed:
                    bad["type_outside_vocab"] += 1
                x1, y1, x2, y2 = (round(v * 1000) for v in b["bbox"])
                if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                    bad["bbox_invalid"] += 1
                if b.get("angle") not in (0, 90, 180, 270):
                    bad["angle_invalid"] += 1
            if not blocks:
                bad["page_without_blocks"] += 1
            if r["mineru_layout"] is not None:
                n_mineru += 1
                for b in json.loads(r["mineru_layout"]):
                    mtypes[b["type"]] += 1
                if r["mineru_agree_f1"] is not None:          # None when MinerU returned no block for the page
                    agree[r["lang"]].append(r["mineru_agree_f1"])
            if rng.random() < 200 / 200000:
                sample.append({"name": r["name"], "blocks": blocks, "mineru": json.loads(r["mineru_layout"] or "[]")})
    missing = sorted(set(src_names) - set(layer_names))
    extra = sorted(set(layer_names) - set(src_names))
    dups = sum(1 for v in layer_names.values() if v > 1)
    res = {
        "source_pages": sum(src_names.values()), "source_unique": len(src_names), "layer_rows": n_rows,
        "missing": len(missing), "extra": len(extra), "duplicate_names": dups,
        "missing_examples": missing[:10], "extra_examples": extra[:10],
        "mineru_present": n_mineru, "mineru_present_rate": round(n_mineru / max(n_rows, 1), 5),
        "problems": dict(bad), "type_counts": dict(types.most_common()), "mineru_type_counts": dict(mtypes.most_common()),
        "block_source": dict(by_src),
        "mineru_agree_f1_by_lang": {k: round(sum(v) / len(v), 4) for k, v in sorted(agree.items()) if v},
        "mineru_degraded_pages_by_lang": dict(sorted(degraded.items())),
        "tagseq_chars_p50_p99_max": [sorted(tlen)[len(tlen) // 2], sorted(tlen)[int(0.99 * len(tlen))], max(tlen)]
        if tlen else None,
    }
    ok = (res["missing"] == 0 and res["extra"] == 0 and dups == 0 and not bad
          and res["mineru_present_rate"] >= 0.995)
    res["status"] = "PASS" if ok else "FAIL"
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.sample_out:
        with open(a.sample_out, "w", encoding="utf-8") as fh:
            for s in sample:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(json.dumps({k: res[k] for k in ("status", "source_pages", "layer_rows", "missing", "extra",
                                          "duplicate_names", "mineru_present_rate", "problems")}, ensure_ascii=False))
    sys.exit(0 if ok else 3)


if __name__ == "__main__":
    main()
