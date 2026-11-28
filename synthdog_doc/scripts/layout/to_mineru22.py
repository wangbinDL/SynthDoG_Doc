"""Synthetic ground truth -> MinerU2.5-Pro 22-type layout blocks (the box system of the real 1M x 5 layout task).

Two modes:
  A  rules only: geometry and reading order from the renderer, ODB 16 classes mapped to MinerU types;
  D  hybrid: same geometry and order, plus MinerU2.5-Pro's own prediction on the same page for the conventions the
     ODB classes cannot express (chart vs image, list containers, what an "abandon" region is in MinerU's terms).
     MinerU never moves a box; it only names or groups exact boxes.

Output blocks follow the ocr_serve / MinerU record schema consumed by docparse.select.unfiltered.serialize_blocks
(type, bbox normalised to [0, 1] with 3 decimals, angle, order) plus provenance (src, gt_idx).
"""
import json


BASE = {
    "text_block": "text", "title": "title", "figure": "image", "figure_caption": "image_caption",
    "figure_footnote": "image_footnote", "table": "table", "table_caption": "table_caption",
    "table_footnote": "table_footnote", "equation_isolated": "equation", "equation_caption": "_eqnum",
    "header": "header", "footer": "footer", "page_number": "page_number", "page_footnote": "page_footnote",
    "reference": "ref_text", "abandon": "aside_text", "code_txt": "code", "code_txt_caption": "code_caption",
}
VOCAB = {"text", "title", "ref_text", "page_number", "header", "image", "footer", "image_caption", "list", "table",
         "equation", "aside_text", "table_caption", "page_footnote", "chart", "table_footnote", "image_footnote",
         "code", "image_block", "phonetic", "code_caption", "algorithm"}
# MinerU names an "abandon" region with one of these; anything else stays aside_text
ABANDON_OK = {"image", "chart", "text", "title", "aside_text", "header", "footer", "page_number", "list"}


def poly_box(p):
    xs, ys = p[0::2], p[1::2]
    return [min(xs), min(ys), max(xs), max(ys)]


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def inside(a, b):
    """fraction of box a inside box b."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0.0


def union(boxes):
    return [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]


def r3(b):
    """thousandths with round(), the same quantisation as the team's to_thousandths (worst case 0.5/1000 per edge)."""
    return [round(min(max(float(v), 0.0), 1.0), 3) for v in b]


TEXTY = {"text", "title", "ref_text", "page_footnote", "header", "footer", "page_number", "image_caption",
         "image_footnote", "table_caption", "table_footnote", "aside_text", "code", "code_caption", "_eqnum"}


def convert(odb, mineru_blocks=None, *, merge_eqnum=True, use_lists=True, pad_lh=0.0, pad_info=0.1, stats=None):
    """odb: synthetic OmniDocBench page dict; mineru_blocks: list of {type, bbox[0..1]} or None (mode A)."""
    W, H = odb["page_info"]["width"], odb["page_info"]["height"]
    dets = sorted(odb["layout_dets"], key=lambda d: d.get("order", 0))
    gt = []
    for k, d in enumerate(dets):
        x1, y1, x2, y2 = poly_box(d["poly"])
        t = BASE.get(d["category_type"], "text")
        lh = 0.0
        if (pad_lh or pad_info) and t in TEXTY and d.get("line_with_spans"):
            lh = sum(poly_box(ln["poly"])[3] - poly_box(ln["poly"])[1] for ln in d["line_with_spans"]) / len(
                d["line_with_spans"])
        gt.append({"k": k, "cat": d["category_type"], "type": t,
                   "box": [x1 / W, y1 / H, x2 / W, y2 / H], "src": "gt", "pad": (pad_lh or pad_info) * lh / W})
    if pad_lh or pad_info:
        # MinerU's text boxes sit ~0.1 line heights wider on each side than the renderer's line boxes. Grow each
        # text-like box sideways by that much, but at most half the gap to any block sharing its rows, and within
        # the page, so padding never creates a new overlap.
        for g in gt:
            if not g["pad"]:
                continue
            x1, y1, x2, y2 = g["box"]
            left, right = g["pad"], g["pad"]
            for o in gt:
                if o is g or min(y2, o["box"][3]) - max(y1, o["box"][1]) <= 0:
                    continue
                if o["box"][2] <= x1:
                    left = min(left, (x1 - o["box"][2]) / 2)
                elif o["box"][0] >= x2:
                    right = min(right, (o["box"][0] - x2) / 2)
                else:
                    left = right = 0.0          # already overlapping on these rows: leave the box as rendered
            left, right = min(max(left, 0.0), x1), min(max(right, 0.0), 1.0 - x2)
            g["pad_x"] = [round(left, 4), round(right, 4)]
            if pad_lh:
                g["box"] = [x1 - left, y1, x2 + right, y2]
    mb = [{"type": b["type"], "box": [float(v) for v in b["bbox"]], "angle": b.get("angle") or 0}
          for b in (mineru_blocks or [])]

    def best_match(box, types=None):
        best, bi = 0.0, None
        for j, m in enumerate(mb):
            if types and m["type"] not in types:
                continue
            v = iou(box, m["box"])
            if v > best:
                best, bi = v, j
        return bi, best

    # equation numbers ride inside the equation box (MinerU has no formula_number class)
    if merge_eqnum:
        for g in gt:
            if g["type"] != "_eqnum":
                continue
            eqs = [e for e in gt if e["type"] == "equation" and
                   min(e["box"][3], g["box"][3]) - max(e["box"][1], g["box"][1]) >
                   0.5 * min(e["box"][3] - e["box"][1], g["box"][3] - g["box"][1])]
            ok = False
            if eqs:
                e = min(eqs, key=lambda e: abs((e["box"][1] + e["box"][3]) - (g["box"][1] + g["box"][3])))
                u = union([e["box"], g["box"]])
                # the merged box must not swallow any other block (a neighbouring column, a caption)
                if not any(o is not e and o is not g and not o.get("drop") and inside(o["box"], u) >= 0.3
                           for o in gt):
                    e["box"] = u
                    e.setdefault("merged", []).append(g["k"])
                    g["drop"] = True
                    ok = True
            if not ok:
                g["type"] = "text"
    gt = [g for g in gt if not g.get("drop")]
    for g in gt:
        if g["type"] == "_eqnum":
            g["type"] = "text"

    if mb:
        for g in gt:
            # rotated text (e.g. vertical exam-margin notes): the renderer's box is right, MinerU knows the angle
            j, v = best_match(g["box"])
            hw = (g["box"][3] - g["box"][1]) * H / max((g["box"][2] - g["box"][0]) * W, 1e-9)
            if j is not None and v >= 0.5 and mb[j]["angle"] in (90, 270) and hw > 1.5:
                g["angle"] = mb[j]["angle"]
            if g["cat"] == "figure":
                # MinerU names graphics by role: chart vs image, and a logo inside the running header is "header"
                j, v = best_match(g["box"], {"image", "chart", "image_block", "header", "footer"})
                if j is not None and v >= 0.5:
                    t = mb[j]["type"]
                    g["type"] = {"image_block": "image"}.get(t, t)
                    g["src"] = "gt+mineru_type"
                elif any(m["type"] in ("header", "footer") and inside(g["box"], m["box"]) >= 0.8 for m in mb):
                    g["type"] = next(m["type"] for m in mb
                                     if m["type"] in ("header", "footer") and inside(g["box"], m["box"]) >= 0.8)
                    g["src"] = "gt+mineru_type"
            elif g["cat"] == "abandon":
                # ODB's "abandon" (ads, decorations, margin notes) has no MinerU class: take MinerU's name for the same
                # region, else the majority type of MinerU boxes lying inside it, else aside_text
                j, v = best_match(g["box"])
                if j is not None and v >= 0.5 and mb[j]["type"] in ABANDON_OK:
                    g["type"] = mb[j]["type"]
                    g["src"] = "gt+mineru_type"
                else:
                    inner = [m["type"] for m in mb if m["type"] in ABANDON_OK and inside(m["box"], g["box"]) >= 0.8]
                    if inner:
                        g["type"] = max(set(inner), key=inner.count)
                        g["src"] = "gt+mineru_type"
        if use_lists:
            # MinerU's post-processed output keeps every list item as its own "text" block and adds a "list"
            # container block right after the last item. Mirror that: a MinerU list box holding 2+ exact text
            # blocks adds a container with their exact union, ordered just after its last member.
            used = set()
            extra = []
            for m in mb:
                if m["type"] != "list":
                    continue
                mem = sorted([g for g in gt if g["type"] == "text" and g["k"] not in used
                              and inside(g["box"], m["box"]) >= 0.8], key=lambda g: g["k"])
                if len(mem) >= 2:
                    ks = [g["k"] for g in mem]
                    u = union([g["box"] for g in mem])
                    # members must be consecutive in reading order (no other body block in between) and their union
                    # must not cover any non-member block (a list never spans another column's text)
                    between = [g for g in gt if ks[0] < g["k"] < ks[-1] and g["k"] not in ks
                               and g["type"] not in ("header", "footer", "page_number")]
                    covered = [g for g in gt if g["k"] not in ks and inside(g["box"], u) >= 0.5]
                    if between or covered:
                        continue
                    used.update(g["k"] for g in mem)
                    last = max(g["k"] for g in mem)
                    extra.append({"k": last + 0.5, "cat": "list", "type": "list",
                                  "box": union([g["box"] for g in mem]), "src": "gt_union+mineru_list",
                                  "merged": [g["k"] for g in mem]})
            gt.extend(extra)
    gt.sort(key=lambda g: g["k"])
    # blocks pushed entirely off the image by the photo-branch perspective warp are invisible: drop them
    keep = []
    for g in gt:
        x1, y1, x2, y2 = r3(g["box"])
        if round(x2 * 1000) > round(x1 * 1000) and round(y2 * 1000) > round(y1 * 1000):
            keep.append(g)
    if stats is not None:
        stats["dropped_offpage"] = len(gt) - len(keep)
    gt = keep
    out = []
    for i, g in enumerate(gt):
        assert g["type"] in VOCAB, g
        gi = sorted(g.get("merged", [])) if g["type"] == "list" else [g["k"]] + sorted(g.get("merged", []))
        blk = {"type": g["type"], "bbox": r3(g["box"]), "angle": g.get("angle", 0), "order": i, "src": g["src"],
               "gt_idx": [int(v) for v in gi]}
        if g.get("pad_x") and any(g["pad_x"]) and not pad_lh:
            blk["pad_x"] = g["pad_x"]           # optional MinerU-style side margin, safe against neighbours
        out.append(blk)
    return out


def tagseq(blocks):
    """the training answer of the layout task (schema v3: thousandths, sequence position = reading order)."""
    parts = []
    for b in sorted(blocks, key=lambda b: b["order"]):
        x1, y1, x2, y2 = (int(round(v * 1000)) for v in b["bbox"])
        parts.append(f"<type>{b['type']}</type><bbox>[{x1},{y1},{x2},{y2}]</bbox>")
        if b.get("angle"):
            parts.append(f"<angle>{b['angle']}</angle>")
    return "".join(parts)


if __name__ == "__main__":
    import sys
    page = json.load(open(sys.argv[1], encoding="utf-8"))
    print(json.dumps(convert(page), ensure_ascii=False, indent=1))
