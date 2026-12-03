"""Side-by-side overlays of layout boxes from several sources on the same page (for review and the portal).

  python3 viz_pages.py --ids ids.txt --out viz/ --src D:dfile:results/d_syn1980.jsonl \
      --src MinerU:blocks:results/mineru_syn1980.jsonl --src Sol:blocks:results/sol_high_syn.jsonl \
      --src PP:pp:results/pp_syn1980.jsonl
"""
import argparse
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

COL = {"text": (40, 90, 220), "title": (220, 40, 40), "list": (0, 150, 150), "ref_text": (0, 120, 160),
       "equation": (160, 60, 200), "table": (230, 140, 0), "table_caption": (240, 190, 40),
       "table_footnote": (200, 170, 90), "image": (30, 160, 60), "chart": (10, 120, 30),
       "image_caption": (120, 200, 60), "image_footnote": (90, 170, 90), "header": (120, 120, 120),
       "footer": (120, 120, 120), "page_number": (80, 80, 80), "page_footnote": (0, 170, 170),
       "aside_text": (200, 0, 200), "code": (200, 80, 0)}
PP2 = {"text": "text", "content": "text", "abstract": "text", "vertical_text": "text", "paragraph_title": "title",
       "doc_title": "title", "image": "image", "chart": "chart", "seal": "image", "header_image": "header",
       "footer_image": "footer", "figure_title": "image_caption", "vision_footnote": "image_footnote",
       "table": "table", "display_formula": "equation", "formula_number": "equation", "header": "header",
       "footer": "footer", "number": "page_number", "footnote": "page_footnote", "reference": "ref_text",
       "reference_content": "ref_text", "algorithm": "code", "aside_text": "aside_text"}


def load(kind, path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if kind == "pp":
            if r.get("status") != "ok":
                continue
            W, H = r["width"], r["height"]
            out[r["record_id"]] = [(PP2.get(b["label"], "text"), [b["box"][0] / W, b["box"][1] / H, b["box"][2] / W,
                                                                  b["box"][3] / H]) for b in r["boxes"]]
        else:
            if not r.get("blocks"):
                continue
            out[r["record_id"]] = [(b["type"], [float(v) for v in b["bbox"]]) for b in r["blocks"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/data/synthdog-doc/layoutbox-1129/results/syn1980_manifest.jsonl")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--src", action="append", required=True, help="label:kind:path (kind blocks | dfile | pp)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--height", type=int, default=900)
    a = ap.parse_args()
    img = {r["record_id"]: r["image"] for r in map(json.loads, open(a.manifest, encoding="utf-8"))}
    srcs = []
    for s in a.src:
        label, kind, path = s.split(":", 2)
        srcs.append((label, load("pp" if kind == "pp" else "blocks", path)))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    for rid in [x.strip() for x in open(a.ids, encoding="utf-8") if x.strip()]:
        if rid not in img:
            continue
        base = Image.open(img[rid]).convert("RGB")
        sc = a.height / base.height
        base = base.resize((int(base.width * sc), a.height))
        w, h = base.size
        panels = []
        for label, data in srcs:
            im = base.copy()
            dr = ImageDraw.Draw(im, "RGBA")
            for k, (t, b) in enumerate(data.get(rid, [])):
                c = COL.get(t, (255, 0, 255))
                dr.rectangle([b[0] * w, b[1] * h, b[2] * w, b[3] * h], outline=c + (255,), fill=c + (30,), width=2)
            dr.rectangle([0, 0, w, 30], fill=(255, 255, 255, 220))
            dr.text((6, 3), f"{label} ({len(data.get(rid, []))})", fill=(0, 0, 0), font=font)
            panels.append(im)
        canvas = Image.new("RGB", (w * len(panels) + 8 * (len(panels) - 1), h), (255, 255, 255))
        for i, p in enumerate(panels):
            canvas.paste(p, (i * (w + 8), 0))
        canvas.save(os.path.join(a.out, f"{rid}.jpg"), quality=82)
    print("viz done", a.out)


if __name__ == "__main__":
    main()
