"""How does MinerU2.5-Pro name and group what the renderer knows exactly?  (convention study for mode D)

For every synthetic page with a MinerU record: which MinerU type covers each GT category, what happens to equation
numbers, lists, figures, abandon regions, and how often MinerU splits a GT paragraph into line-sized boxes.

  python3 mineru_conventions.py --mineru results/mineru_syn1980.jsonl --out results/mineru_conventions.json
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import box_metrics as M  # noqa: E402
from to_mineru22 import inside, iou  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/data/synthdog-doc/layoutbox-1129/results/syn1980_manifest.jsonl")
    ap.add_argument("--mineru", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    img = {r["record_id"]: r["image"] for r in map(json.loads, open(a.manifest, encoding="utf-8"))}
    cover = collections.defaultdict(collections.Counter)      # GT category -> MinerU type covering it (IoU>=.5)
    eqnum = collections.Counter()
    lists = collections.Counter()
    split = collections.defaultdict(lambda: [0, 0])            # script -> [GT multi-line text blocks, split by MinerU]
    per_script_ratio = collections.defaultdict(lambda: [0, 0])  # script -> [GT text blocks, MinerU text boxes]
    n = 0
    for line in open(a.mineru, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") != "ok" or r["record_id"] not in img:
            continue
        rid = r["record_id"]
        d = os.path.dirname(os.path.dirname(img[rid]))
        g = json.load(open(f"{d}/gt/{rid}.json", encoding="utf-8"))
        m = json.load(open(f"{d}/gt/{rid}.meta.json", encoding="utf-8"))
        lang = m["lang"]
        script = ("rtl" if lang in ("ar", "ur", "fa") else "indic" if lang in ("hi", "bn") else
                  "cjk" if lang in ("zh-Hans", "zh-Hant", "ja", "ko") else "thai" if lang == "th" else "latin_cyr")
        W, H = g["page_info"]["width"], g["page_info"]["height"]
        gts = [(b["category_type"], [v / s for v, s in zip(M.poly_box(b["poly"]), (W, H, W, H))],
                len(b.get("line_with_spans") or [])) for b in g["layout_dets"]]
        mb = [(b["type"], [float(v) for v in b["bbox"]]) for b in r["blocks"]]
        n += 1
        for cat, box, nl in gts:
            best = max(((iou(box, mbox), t) for t, mbox in mb), default=(0, None))
            if best[0] >= 0.5:
                cover[cat][best[1]] += 1
            else:
                cont = [t for t, mbox in mb if inside(box, mbox) >= 0.8]
                cover[cat]["(inside " + (cont[0] if cont else "none") + ")"] += 1
            if cat == "equation_caption":
                cont = [t for t, mbox in mb if inside(box, mbox) >= 0.8]
                eqnum["inside_equation" if "equation" in cont else ("inside_" + cont[0]) if cont else "uncovered"] += 1
            if cat == "text_block":
                per_script_ratio[script][0] += 1
                if nl >= 2:
                    split[script][0] += 1
                    parts = [mbox for t, mbox in mb if inside(mbox, box) >= 0.8 and t == "text"]
                    if len(parts) >= 2:
                        split[script][1] += 1
        per_script_ratio[script][1] += sum(1 for t, _ in mb if t == "text")
        for t, mbox in mb:
            if t != "list":
                continue
            members = [cat for cat, box, _ in gts if inside(box, mbox) >= 0.8]
            nested_text = [1 for t2, b2 in mb if t2 != "list" and inside(b2, mbox) >= 0.8]
            lists["list_boxes"] += 1
            lists["gt_members_total"] += len(members)
            lists["with_nested_mineru_boxes"] += bool(nested_text)
            lists[f"gt_member_count={min(len(members), 5)}"] += 1
    res = {"pages": n,
           "gt_category_to_mineru_type": {k: dict(v.most_common()) for k, v in sorted(cover.items())},
           "equation_number": dict(eqnum), "lists": dict(lists),
           "multi_line_text_block_split_into_2plus_mineru_text_boxes": {
               k: {"blocks": v[0], "split": v[1], "rate": round(v[1] / v[0], 3) if v[0] else None}
               for k, v in sorted(split.items())},
           "text_boxes_gt_vs_mineru": {k: {"gt": v[0], "mineru": v[1]} for k, v in sorted(per_script_ratio.items())}}
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
