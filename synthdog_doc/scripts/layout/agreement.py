"""Teacher compatibility: how closely does a block set follow MinerU2.5-Pro's own conventions on the same page?

This is NOT a quality score (MinerU is not ground truth); it measures how much a candidate label source would look
like the real 1M x 5 layout labels, which all come from MinerU. Fine-grained 22-type labels, Hungarian IoU matching.

  python3 agreement.py --ref mineru:results/mineru_syn1980.jsonl --cand D:dmode --cand A:amode \
      --cand sol:blocks:results/sol_high_syn.jsonl --out results/agreement_syn.json
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import box_metrics as M  # noqa: E402
import to_mineru22 as T  # noqa: E402

PP2MINERU = {
    "text": "text", "content": "text", "abstract": "text", "vertical_text": "text", "paragraph_title": "title",
    "doc_title": "title", "image": "image", "chart": "chart", "seal": "image", "header_image": "image",
    "footer_image": "image", "figure_title": "image_caption", "vision_footnote": "image_footnote", "table": "table",
    "display_formula": "equation", "header": "header", "footer": "footer", "number": "page_number",
    "footnote": "page_footnote", "reference": "ref_text", "reference_content": "ref_text", "algorithm": "algorithm",
    "aside_text": "aside_text",
}


def load_blocks(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") not in ("ok", "empty") or not r.get("blocks"):
            continue
        out[r["record_id"]] = [(b["type"], [float(v) for v in b["bbox"]]) for b in r["blocks"]]
    return out


def load_pp(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("status") != "ok":
            continue
        W, H = r["width"], r["height"]
        out[r["record_id"]] = [(PP2MINERU[b["label"]], [b["box"][0] / W, b["box"][1] / H, b["box"][2] / W,
                                                        b["box"][3] / H])
                               for b in r["boxes"] if b["label"] in PP2MINERU]
    return out


def score(ref, cand):
    rb = [b for _, b in ref]
    cb = [b for _, b in cand]
    iou = M.iou_matrix(rb, cb)
    s = {"n_ref": len(rb), "n_cand": len(cb)}
    m50 = M.match(iou, 0.5)
    s["tp50"] = len(m50)
    s["tp75"] = len(M.match(iou, 0.75))
    s["same"] = sum(1 for i, j in m50 if ref[i][0] == cand[j][0])
    if iou.size:
        same = np.array([[ref[i][0] == cand[j][0] for j in range(len(cand))] for i in range(len(ref))])
        mc = M.match(np.where(same, iou, 0.0), 0.5)
    else:
        mc = []
    s["tpc"] = len(mc)
    per = collections.defaultdict(lambda: [0, 0, 0])
    for t, _ in ref:
        per[t][0] += 1
    for t, _ in cand:
        per[t][1] += 1
    for i, j in mc:
        per[ref[i][0]][2] += 1
    s["per"] = per
    s["conf"] = collections.Counter(f"{ref[i][0]}->{cand[j][0]}" for i, j in m50 if ref[i][0] != cand[j][0])
    return s


def agg(rows):
    a = collections.Counter()
    per = collections.defaultdict(lambda: [0, 0, 0])
    conf = collections.Counter()
    for s in rows:
        for k in ("n_ref", "n_cand", "tp50", "tp75", "same", "tpc"):
            a[k] += s[k]
        for t, v in s["per"].items():
            for q in range(3):
                per[t][q] += v[q]
        conf.update(s["conf"])

    def f1(tp, x, y):
        return round(2 * tp / (x + y), 4) if x + y else 0.0
    return {"pages": len(rows), "ref_boxes": a["n_ref"], "cand_boxes": a["n_cand"],
            "F1_50": f1(a["tp50"], a["n_ref"], a["n_cand"]), "F1_75": f1(a["tp75"], a["n_ref"], a["n_cand"]),
            "type_agree": round(a["same"] / a["tp50"], 4) if a["tp50"] else 0.0,
            "F1c_50": f1(a["tpc"], a["n_ref"], a["n_cand"]),
            "per_type": {t: {"ref": v[0], "cand": v[1], "F1c": f1(v[2], v[0], v[1])} for t, v in sorted(per.items())},
            "top_type_confusions": conf.most_common(12)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/data/synthdog-doc/layoutbox-1129/results/syn1980_manifest.jsonl")
    ap.add_argument("--ref", required=True, help="name:path of MinerU records")
    ap.add_argument("--cand", action="append", required=True,
                    help="name:dmode | name:amode | name:blocks:path | name:pp:path")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--group", action="append", default=["subset", "script", "branch", "doc_type"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump-d", default=None, help="optional jsonl with the D blocks per page")
    a = ap.parse_args()
    gt = M.load_gt_syn(a.manifest)
    img = {r["record_id"]: r["image"] for r in map(json.loads, open(a.manifest, encoding="utf-8"))}
    rname, rpath = a.ref.split(":", 1)
    ref = load_blocks(rpath)
    ids = sorted(set(ref) & set(gt))
    if a.ids:
        keep = {x.strip() for x in open(a.ids, encoding="utf-8") if x.strip()}
        ids = [i for i in ids if i in keep]
    odb = {}
    for rid in ids:
        d = os.path.dirname(os.path.dirname(img[rid]))
        odb[rid] = json.load(open(f"{d}/gt/{rid}.json", encoding="utf-8"))
    mineru_raw = {}
    for line in open(rpath, encoding="utf-8"):
        r = json.loads(line)
        if r.get("blocks"):
            mineru_raw[r["record_id"]] = r["blocks"]
    cands = {}
    dump = open(a.dump_d, "w", encoding="utf-8") if a.dump_d else None
    for spec in a.cand:
        parts = spec.split(":", 2)
        name, kind = parts[0], parts[1]
        if kind in ("dmode", "amode", "dpad"):
            c = {}
            for rid in ids:
                bl = T.convert(odb[rid], mineru_raw.get(rid) if kind in ("dmode", "dpad") else None,
                               pad_lh=0.1 if kind == "dpad" else 0.0)
                c[rid] = [(b["type"], b["bbox"]) for b in bl]
                if dump and kind == "dmode":
                    dump.write(json.dumps({"record_id": rid, "blocks": bl}, ensure_ascii=False) + "\n")
            cands[name] = c
        elif kind == "blocks":
            cands[name] = load_blocks(parts[2])
        elif kind == "pp":
            cands[name] = load_pp(parts[2])
    res = {"reference": rname, "pages": len(ids), "systems": {}}
    for name, c in cands.items():
        common = [rid for rid in ids if rid in c]
        rows, groups = [], collections.defaultdict(list)
        for rid in common:
            s = score(ref[rid], c[rid])
            rows.append(s)
            for gk in a.group:
                groups[f"{gk}={gt[rid]['group'].get(gk)}"].append(s)
        res["systems"][name] = {**agg(rows), "groups": {g: {k: v for k, v in agg(r).items()
                                                            if k not in ("per_type", "top_type_confusions")}
                                                        for g, r in sorted(groups.items())}}
        x = res["systems"][name]
        print(name, json.dumps({k: x[k] for k in ("pages", "ref_boxes", "cand_boxes", "F1_50", "F1_75", "type_agree",
                                                   "F1c_50")}))
    json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
