"""Layout-box quality: predicted boxes (MinerU2.5-Pro / PP-DocLayoutV3 / LLM) vs ground truth.

Ground truth: synthetic bench pages (exact render boxes, ODB 16 classes, line boxes) or official OmniDocBench
(human boxes). Every system's labels are mapped to one coarse taxonomy so systems with different vocabularies can be
compared; equation numbers and ignore/mask regions are excluded from both sides.

Metrics per page, aggregated over pages:
  agnostic P/R/F1 @IoU 0.5 and 0.75 (Hungarian matching on IoU), mean IoU of matched pairs;
  class agreement on matched pairs and class-aware F1 @0.5 (matching restricted to the same coarse class);
  synthetic only: text-line coverage (line centre inside a predicted box), inside a text-like box, covered by 2+
  boxes, and clipped (< 90 % of the line inside its best box) -- what decides whether crops lose or repeat text.

  python3 box_metrics.py --gt syn --pred mineru:results/mineru_syn1980.jsonl --pred pp:results/pp_syn1980.jsonl \
      --out results/metrics_syn.json
"""
import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

IGN = "_ignore"
EQN = "_eqnum"
COARSE = ["text", "title", "figure", "caption", "table", "equation", "furniture", "note", "reference", "code",
          "aside"]
TEXTLIKE = {"text", "title", "caption", "furniture", "note", "reference", "code", "aside"}

MAP_ODB = {  # synthetic GT and official OmniDocBench GT
    "text_block": "text", "title": "title", "figure": "figure", "figure_caption": "caption",
    "figure_footnote": "note", "table": "table", "table_caption": "caption", "table_footnote": "note",
    "equation_isolated": "equation", "equation_caption": EQN, "header": "furniture", "footer": "furniture",
    "page_number": "furniture", "page_footnote": "note", "reference": "reference", "abandon": "aside",
    "code_txt": "code", "code_txt_caption": "caption", "equation_explanation": "text",
    "list_group": IGN, "equation_semantic": IGN,
}
MAP_MINERU = {  # containers (list, image_block) hold boxes that are scored themselves -> ignored, like ODB list_group
    "text": "text", "title": "title", "doc_title": "title", "paragraph_title": "title", "list": IGN,
    "list_item": "text", "index": "text", "phonetic": "text", "ref_text": "reference", "equation": "equation",
    "equation_block": "equation", "formula_number": EQN, "table": "table", "table_caption": "caption",
    "table_footnote": "note", "image": "figure", "chart": "figure", "image_block": IGN, "unknown": "figure",
    "image_caption": "caption", "image_footnote": "note", "caption": "caption", "footnote": "note",
    "code": "code", "code_caption": "caption", "algorithm": "code", "header": "furniture", "footer": "furniture",
    "page_number": "furniture", "page_footnote": "note", "aside_text": "aside",
}
# the LLM was asked for one box per whole list (no separate items), so its list boxes are content, not containers
MAP_SOL = dict(MAP_MINERU, list="text", image_block="figure")
MAP_PP = {
    "text": "text", "content": "text", "abstract": "text", "vertical_text": "text", "paragraph_title": "title",
    "doc_title": "title", "image": "figure", "chart": "figure", "seal": "figure", "header_image": "furniture",
    "footer_image": "furniture", "figure_title": "caption", "vision_footnote": "note", "table": "table",
    "display_formula": "equation", "formula_number": EQN, "header": "furniture", "footer": "furniture",
    "number": "furniture", "footnote": "note", "reference": "reference", "reference_content": "reference",
    "algorithm": "code", "aside_text": "aside", "inline_formula": IGN,
}


def coarse_gt(cat, ignore_flag=False):
    if ignore_flag or cat.endswith("_mask"):
        return IGN
    return MAP_ODB.get(cat, IGN)


def poly_box(p):
    xs, ys = p[0::2], p[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-12)


def frac_inside(a, b):
    """area fraction of each box in a that lies inside each box in b."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    a, b = np.asarray(a, float), np.asarray(b, float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(aa[:, None], 1e-12)


def match(iou, thr):
    if iou.size == 0:
        return []
    r, c = linear_sum_assignment(-iou)
    return [(i, j) for i, j in zip(r, c) if iou[i, j] >= thr]


# ---------------------------------------------------------------- loaders: every page -> dict of normalised boxes
def load_gt_syn(manifest):
    pages = {}
    for r in map(json.loads, open(manifest, encoding="utf-8")):
        d = os.path.dirname(os.path.dirname(r["image"]))
        g = json.load(open(f"{d}/gt/{r['record_id']}.json", encoding="utf-8"))
        m = json.load(open(f"{d}/gt/{r['record_id']}.meta.json", encoding="utf-8"))
        W, H = g["page_info"]["width"], g["page_info"]["height"]
        boxes, cats, lines, nchar, lcat = [], [], [], [], []
        for b in g["layout_dets"]:
            x1, y1, x2, y2 = poly_box(b["poly"])
            boxes.append([x1 / W, y1 / H, x2 / W, y2 / H])
            cats.append(coarse_gt(b["category_type"]))
            for ln in b.get("line_with_spans") or []:
                lx1, ly1, lx2, ly2 = poly_box(ln["poly"])
                t = (ln.get("text") or "").strip()
                if t:
                    lines.append([lx1 / W, ly1 / H, lx2 / W, ly2 / H])
                    nchar.append(len(t))
                    lcat.append(cats[-1])
        lang = m["lang"]
        script = ("rtl" if lang in ("ar", "ur", "fa") else "indic" if lang in ("hi", "bn") else
                  "cjk" if lang in ("zh-Hans", "zh-Hant", "ja", "ko") else "thai" if lang == "th" else "latin_cyr")
        pages[r["record_id"]] = {"boxes": boxes, "cats": cats, "lines": lines, "nchar": nchar, "lcat": lcat,
                                 "order": list(range(len(boxes))), "raw_cats": [
            b["category_type"] for b in g["layout_dets"]],
            "group": {"lang": lang, "script": script, "doc_type": m["doc_type"], "branch": m["degrade"]["branch"],
                      "subset": ("clean_latin_digital" if script == "latin_cyr" and m["degrade"]["branch"] == "digital"
                                 else "rtl" if script == "rtl" else "other")}}
    return pages


def load_gt_odb(path):
    pages = {}
    for p in json.load(open(path, encoding="utf-8")):
        pi = p["page_info"]
        W, H = pi["width"], pi["height"]
        rid = os.path.splitext(os.path.basename(pi["image_path"]))[0]
        boxes, cats = [], []
        for b in p["layout_dets"]:
            x1, y1, x2, y2 = poly_box(b["poly"])
            boxes.append([x1 / W, y1 / H, x2 / W, y2 / H])
            cats.append(coarse_gt(b["category_type"], b.get("ignore", False)))
        att = pi.get("page_attribute") or {}
        lang = att.get("sdd_lang")
        script = None if lang is None else (
            "rtl" if lang in ("ar", "ur", "fa") else "indic" if lang in ("hi", "bn") else
            "cjk" if lang in ("zh-Hans", "zh-Hant", "ja", "ko") else "thai" if lang == "th" else "latin_cyr")
        pages[rid] = {"boxes": boxes, "cats": cats, "lines": [], "nchar": [],
                      "order": [b.get("order") for b in p["layout_dets"]], "raw_cats": [b["category_type"] for b in
                                                                              p["layout_dets"]],
                      "group": {"source": att.get("data_source"), "language": att.get("language"),
                                "layout": att.get("layout"), "script": script,
                                "born_digital": att.get("born_digital")}}
    return pages


def load_pred(kind, path):
    out, status = {}, collections.Counter()
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = r.get("record_id")
        st = r.get("status") or ("ok" if r.get("blocks") else "error")
        if kind == "pp":
            if st != "ok":
                status[st] += 1
                continue
            W, H = r["width"], r["height"]
            boxes = [[b["box"][0] / W, b["box"][1] / H, b["box"][2] / W, b["box"][3] / H] for b in r["boxes"]]
            types = [b["label"] for b in r["boxes"]]
            mp = MAP_PP
        else:
            if st not in ("ok", "empty") and not r.get("blocks"):
                status[st] += 1
                continue
            blocks = r.get("blocks") or []
            boxes = [list(map(float, b["bbox"])) for b in blocks]
            types = [b["type"] for b in blocks]
            mp = MAP_SOL if kind == "sol" else MAP_MINERU
        cats = [mp.get(t, "text" if kind != "pp" else IGN) for t in types]
        out[rid] = {"boxes": boxes, "cats": cats, "types": types, "ordered": kind != "pp"}
        status["ok"] += 1
    return out, status


# ---------------------------------------------------------------- per-page scoring
def score_page(gt, pr):
    gb = [b for b, c in zip(gt["boxes"], gt["cats"]) if c not in (IGN, EQN)]
    gc = [c for c in gt["cats"] if c not in (IGN, EQN)]
    ign = [b for b, c in zip(gt["boxes"], gt["cats"]) if c in (IGN, EQN)]
    pb0 = [b for b, c in zip(pr["boxes"], pr["cats"]) if c not in (IGN, EQN)]
    pc0 = [c for c in pr["cats"] if c not in (IGN, EQN)]
    # predictions lying mostly inside an ignore region are neither TP nor FP
    keep = np.ones(len(pb0), bool)
    if ign and pb0:
        keep = frac_inside(pb0, ign).max(axis=1) < 0.5
    pb = [b for b, k in zip(pb0, keep) if k]
    pc = [c for c, k in zip(pc0, keep) if k]
    iou = iou_matrix(gb, pb)
    # equation numbers: conventions differ (MinerU-style boxes include the number, ODB keeps it apart), so an
    # equation matches either its own box or its union with the number box on the same line, whichever fits better
    eqn = [b for b, c in zip(gt["boxes"], gt["cats"]) if c == EQN]
    if eqn and pb:
        for i, (b, c) in enumerate(zip(gb, gc)):
            if c != "equation":
                continue
            u = list(b)
            for e in eqn:
                ov = min(b[3], e[3]) - max(b[1], e[1])
                if ov > 0.5 * min(b[3] - b[1], e[3] - e[1]):
                    u = [min(u[0], e[0]), min(u[1], e[1]), max(u[2], e[2]), max(u[3], e[3])]
            if u != list(b):
                iou[i] = np.maximum(iou[i], iou_matrix([u], pb)[0])
    s = {"n_gt": len(gb), "n_pred": len(pb)}
    for thr in (0.5, 0.75):
        m = match(iou, thr)
        s[f"tp{int(thr * 100)}"] = len(m)
        if thr == 0.5:
            s["iou_sum"] = float(sum(iou[i, j] for i, j in m))
            s["cls_same"] = sum(1 for i, j in m if gc[i] == pc[j])
            conf = collections.Counter((gc[i], pc[j]) for i, j in m)
            s["conf"] = {f"{a}->{b}": n for (a, b), n in conf.items()}
    # class-aware: Hungarian with IoU zeroed across classes
    if iou.size:
        same = np.array([[gc[i] == pc[j] for j in range(len(pc))] for i in range(len(gc))])
        s["tpc50"] = len(match(np.where(same, iou, 0.0), 0.5))
    else:
        s["tpc50"] = 0
    per = collections.defaultdict(lambda: [0, 0, 0])  # class -> [gt, pred, tp-classaware]
    for c in gc:
        per[c][0] += 1
    for c in pc:
        per[c][1] += 1
    if iou.size:
        for i, j in match(np.where(same, iou, 0.0), 0.5):
            per[gc[i]][2] += 1
    s["per"] = {k: v for k, v in per.items()}
    # granularity: GT boxes split across 2+ predictions / predictions merging 2+ GT boxes
    if gb and pb:
        fg = frac_inside(gb, pb)                    # fraction of each GT box inside each prediction
        s["split"] = int((((fg >= 0.2).sum(axis=1) >= 2) & (fg.max(axis=1) < 0.8)).sum())
        s["merge"] = int(((fg >= 0.6).sum(axis=0) >= 2).sum())
        # objects (table / equation / figure) a crop would capture whole: same class, >= 98 % inside, IoU >= 0.8
        for cls in ("table", "equation", "figure"):
            gi = [i for i, c in enumerate(gc) if c == cls]
            s[f"obj_{cls}"] = len(gi)
            s[f"objok_{cls}"] = sum(1 for i in gi if any(pc[j] == cls and fg[i, j] >= 0.98 and iou[i, j] >= 0.8
                                                          for j in range(len(pb))))
    else:
        s["split"] = s["merge"] = 0
        for cls in ("table", "equation", "figure"):
            s[f"obj_{cls}"] = sum(1 for c in gc if c == cls)
            s[f"objok_{cls}"] = 0
    # reading order on matched, non-furniture pairs (systems whose list order is their reading order)
    if pr.get("ordered", True) and gt.get("order") is not None:
        go = [o for o, c in zip(gt["order"], gt["cats"]) if c not in (IGN, EQN)]
        m = [(i, j) for i, j in match(iou, 0.5) if gc[i] != "furniture" and go[i] is not None]
        if len(m) >= 3:
            from scipy.stats import kendalltau
            tau = kendalltau([go[i] for i, _ in m], [j for _, j in m]).statistic
            if tau == tau:
                s["tau_sum"], s["tau_n"] = float(tau), 1
    tl = [k for k, c in enumerate(gt.get("lcat") or []) if c in TEXTLIKE]
    if tl:
        L, nc = [gt["lines"][k] for k in tl], np.asarray([gt["nchar"][k] for k in tl], float)
        s["lines"], s["chars"] = len(L), float(nc.sum())
        if pb:
            # the renderer's line boxes include ascender/descender space a tight detector box rightly leaves out,
            # so containment is tested on the line's core band (15 %..85 % of its height, full width)
            core = [[b[0], b[1] + 0.15 * (b[3] - b[1]), b[2], b[3] - 0.15 * (b[3] - b[1])] for b in L]
            fin = frac_inside(core, pb)
            cx = np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in L])
            P = np.asarray(pb)
            inside = ((cx[:, None, 0] >= P[None, :, 0]) & (cx[:, None, 0] <= P[None, :, 2]) &
                      (cx[:, None, 1] >= P[None, :, 1]) & (cx[:, None, 1] <= P[None, :, 3]))
            texty = np.array([c in TEXTLIKE for c in pc])
            it = inside & texty[None, :]
            cov = inside.any(axis=1)
            covt = it.any(axis=1)
            best = np.where(it, fin, 0).max(axis=1)
            s["l_cov"] = int(cov.sum())
            s["l_cov_text"] = int(covt.sum())
            s["l_multi"] = int((it.sum(axis=1) >= 2).sum())
            s["l_clip"] = int(((best < 0.98) & covt).sum())
            s["c_lost"] = float(nc[~covt].sum())
            s["c_clip"] = float(nc[covt & (best < 0.98)].sum())
            s["c_dup"] = float(nc[it.sum(axis=1) >= 2].sum())
        else:
            s.update(l_cov=0, l_cov_text=0, l_multi=0, l_clip=0, c_lost=float(nc.sum()), c_clip=0.0, c_dup=0.0)
    return s


def aggregate(rows):
    a = collections.Counter()
    conf = collections.Counter()
    per = collections.defaultdict(lambda: [0, 0, 0])
    for s in rows:
        for k, v in s.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                a[k] += v
        for k, v in s.get("conf", {}).items():
            conf[k] += v
        for k, v in s.get("per", {}).items():
            for t in range(3):
                per[k][t] += v[t]

    def f1(tp, g, p):
        pr = tp / p if p else 0.0
        rc = tp / g if g else 0.0
        return pr, rc, (2 * pr * rc / (pr + rc) if pr + rc else 0.0)

    out = {"pages": len(rows), "gt_boxes": a["n_gt"], "pred_boxes": a["n_pred"]}
    for thr in (50, 75):
        p, r, f = f1(a[f"tp{thr}"], a["n_gt"], a["n_pred"])
        out[f"P{thr}"], out[f"R{thr}"], out[f"F1_{thr}"] = round(p, 4), round(r, 4), round(f, 4)
    out["mIoU50"] = round(a["iou_sum"] / a["tp50"], 4) if a["tp50"] else 0.0
    out["cls_agree"] = round(a["cls_same"] / a["tp50"], 4) if a["tp50"] else 0.0
    out["F1c_50"] = round(f1(a["tpc50"], a["n_gt"], a["n_pred"])[2], 4)
    out["split_rate"] = round(a["split"] / a["n_gt"], 4) if a["n_gt"] else 0.0
    out["merge_rate"] = round(a["merge"] / a["n_pred"], 4) if a["n_pred"] else 0.0
    for cls in ("table", "equation", "figure"):
        if a[f"obj_{cls}"]:
            out[f"crop_ok_{cls}"] = round(a[f"objok_{cls}"] / a[f"obj_{cls}"], 4)
    if a["tau_n"]:
        out["order_tau"] = round(a["tau_sum"] / a["tau_n"], 4)
    if a["lines"]:
        out["lines"] = a["lines"]
        for k in ("l_cov", "l_cov_text", "l_multi", "l_clip"):
            out[k] = round(a[k] / a["lines"], 4)
        for k in ("c_lost", "c_clip", "c_dup"):
            out[k] = round(a[k] / a["chars"], 4)
    out["per_class"] = {k: {"gt": v[0], "pred": v[1], "F1c": round(f1(v[2], v[0], v[1])[2], 4)}
                        for k, v in sorted(per.items())}
    out["top_confusions"] = [(k, n) for k, n in conf.most_common(40) if k.split("->")[0] != k.split("->")[1]][:12]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, choices=("syn", "odb"))
    ap.add_argument("--manifest", default="/data/synthdog-doc/layoutbox-1129/results/syn1980_manifest.jsonl")
    ap.add_argument("--odb-json", default="/data/omnidocbench-full/OmniDocBench.json")
    ap.add_argument("--pred", action="append", required=True, help="name:kind:path (kind = pp | blocks)")
    ap.add_argument("--common", action="store_true", help="score only pages every system returned")
    ap.add_argument("--ids", default=None, help="restrict to these record_ids")
    ap.add_argument("--group", action="append", default=[], help="group key(s) for breakdowns")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-page", default=None, help="optional jsonl with per-page scores")
    a = ap.parse_args()
    gt = load_gt_syn(a.manifest) if a.gt == "syn" else load_gt_odb(a.odb_json)
    preds, stat = {}, {}
    for spec in a.pred:
        name, kind, path = spec.split(":", 2)
        preds[name], stat[name] = load_pred(kind, path)
    ids = set(gt)
    if a.ids:
        ids &= {x.strip() for x in open(a.ids, encoding="utf-8") if x.strip()}
    if a.common:
        for p in preds.values():
            ids &= set(p)
    ids = sorted(ids)
    res = {"gt": a.gt, "n_pages": len(ids), "status": {k: dict(v) for k, v in stat.items()}, "systems": {}}
    pp_f = open(a.per_page, "w", encoding="utf-8") if a.per_page else None
    for name, pred in preds.items():
        rows, groups = [], collections.defaultdict(list)
        missing = 0
        for rid in ids:
            pr = pred.get(rid)
            if pr is None:  # a missing / failed page scores as an empty prediction
                missing += 1
                pr = {"boxes": [], "cats": []}
            s = score_page(gt[rid], pr)
            rows.append(s)
            for gk in a.group:
                groups[f"{gk}={gt[rid]['group'].get(gk)}"].append(s)
            if pp_f:
                pp_f.write(json.dumps({"system": name, "record_id": rid, **{k: v for k, v in s.items()
                                                                            if k not in ("conf", "per")}}) + "\n")
        agg = aggregate(rows)
        agg["missing_pages_scored_empty"] = missing
        agg["groups"] = {g: {k: v for k, v in aggregate(r).items() if k not in ("per_class", "top_confusions")}
                         for g, r in sorted(groups.items())}
        res["systems"][name] = agg
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, agg in res["systems"].items():
        line = {k: agg.get(k) for k in ("pages", "gt_boxes", "pred_boxes", "P50", "R50", "F1_50", "F1_75", "mIoU50",
                                        "cls_agree", "F1c_50", "split_rate", "merge_rate", "order_tau", "crop_ok_table",
                                        "crop_ok_equation", "crop_ok_figure", "l_cov_text", "c_lost", "c_clip", "c_dup",
                                        "missing_pages_scored_empty")}
        print(name, json.dumps(line))


if __name__ == "__main__":
    main()
