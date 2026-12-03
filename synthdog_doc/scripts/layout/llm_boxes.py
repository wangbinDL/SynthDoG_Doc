"""Layout boxes from a gateway VLM (default GPT-6.1-Sol) in the MinerU2.5-Pro 22-type box system.

One request per page; resumable (rows already ok in --out are skipped); every row keeps the raw response, parsed
blocks (bbox normalised to [0,1]), stop reason, token usage and latency.

  python3 llm_boxes.py --manifest syn.jsonl --ids ids.txt --model gpt-6.1-sol --effort medium --coord norm \
      --out sol_boxes.jsonl --concurrency 8
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthdog_doc import llm  # noqa: E402

TYPES = """\
- title: any heading (document title, section / subsection heading, slide title).
- text: a paragraph or other block of running text (abstract, author line, question stem, answer option line, \
plain lines). One box per paragraph.
- list: a bulleted or numbered list; the whole list is ONE box.
- ref_text: ONE bibliography / reference entry (one box per entry).
- equation: a display (standalone) formula; include its equation number if it sits on the same line.
- table: the table grid itself (without its caption or notes).
- table_caption: the caption / title of a table.
- table_footnote: notes / source lines directly under a table.
- image: a photo, illustration, diagram, logo, icon, or other non-data graphic.
- chart: a data chart or plot (bar, line, pie, scatter, area, map with data ...).
- image_caption: the caption / title of an image or chart.
- image_footnote: notes / source lines directly under an image or chart.
- code: a block of program code. code_caption: its caption. algorithm: a pseudo-code / algorithm block.
- header: running header at the top of the page (journal name, chapter name, date line ...).
- footer: running footer at the bottom of the page (except the page number).
- page_number: the page number.
- page_footnote: footnotes at the bottom of the page body.
- aside_text: text in the margin or a sidebar outside the main flow (marginal notes, vertical margin text, \
advertisement copy, pull-out boxes that are not part of the reading flow).
- phonetic: ruby / furigana reading annotations (rare)."""

PROMPT_NORM = """You are a document layout detector. Detect every layout element on this page image and return \
its type and bounding box.

Allowed types (use exactly these names):
{types}

Rules:
1. Cover ALL visible content: every piece of text belongs to exactly one box; graphics, charts and tables get their \
own boxes. Do not merge separate paragraphs or columns into one box, and do not split one paragraph into lines.
2. Boxes must be tight around the ink of the element.
3. Coordinates: integers on a 0-1000 grid relative to THIS image: x is measured from the left edge (0) to the right \
edge (1000) of the image width, y from the top edge (0) to the bottom edge (1000) of the image height. \
bbox = [x1, y1, x2, y2] with x1 < x2 and y1 < y2.
4. List the elements in human reading order (for right-to-left scripts such as Arabic / Urdu / Persian, columns run \
right to left; for vertical Japanese / Chinese, columns run right to left).
5. Output ONLY a JSON object, no prose, no code fences:
{{"blocks": [{{"type": "title", "bbox": [x1, y1, x2, y2]}}, ...]}}"""

PROMPT_PIXEL = PROMPT_NORM.replace(
    "3. Coordinates: integers on a 0-1000 grid relative to THIS image: x is measured from the left edge (0) to the right \
edge (1000) of the image width, y from the top edge (0) to the bottom edge (1000) of the image height. \
bbox = [x1, y1, x2, y2] with x1 < x2 and y1 < y2.",
    "3. Coordinates: integer PIXEL coordinates of THIS image, which is {w} pixels wide and {h} pixels high; origin at \
the top-left corner. bbox = [x1, y1, x2, y2] with 0 <= x1 < x2 <= {w} and 0 <= y1 < y2 <= {h}.")

VALID = {"title", "text", "list", "ref_text", "equation", "table", "table_caption", "table_footnote", "image",
         "chart", "image_caption", "image_footnote", "code", "code_caption", "algorithm", "header", "footer",
         "page_number", "page_footnote", "aside_text", "phonetic", "image_block"}
_lock = threading.Lock()


def parse(text, coord, w, h):
    obj = llm.extract_json(text)
    blocks = obj.get("blocks") if isinstance(obj, dict) else obj
    out, bad = [], 0
    for b in blocks or []:
        try:
            t = str(b["type"]).strip().lower()
            x1, y1, x2, y2 = (float(v) for v in b["bbox"][:4])
        except (KeyError, TypeError, ValueError, IndexError):
            bad += 1
            continue
        sx, sy = (1000.0, 1000.0) if coord == "norm" else (float(w), float(h))
        x1, x2 = sorted((x1 / sx, x2 / sx))
        y1, y2 = sorted((y1 / sy, y2 / sy))
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
        if x2 - x1 <= 0 or y2 - y1 <= 0 or t not in VALID:
            bad += 1
            continue
        out.append({"type": t, "bbox": [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)]})
    return out, bad


def run_one(row, model, effort, coord, max_tokens, timeout, key):
    t0 = time.time()
    with Image.open(row["image"]) as im:
        w, h = im.size
    prompt = (PROMPT_NORM if coord == "norm" else PROMPT_PIXEL).format(types=TYPES, w=w, h=h)
    rec = {"record_id": row["record_id"], "model": model, "effort": effort, "coord": coord, "width": w, "height": h}
    try:
        text, meta = llm.call(model, prompt, images=[row["image"]], max_tokens=max_tokens, effort=effort,
                              timeout=timeout, retries=3, key=key)
        stop = meta.get("stop")
        blocks, bad = parse(text, coord, w, h)
        status = "truncated" if stop in ("max_tokens", "length") else ("ok" if blocks else "empty")
        rec.update(status=status, blocks=blocks, n_bad=bad, stop=stop, usage=meta.get("usage"),
                   reported_model=meta.get("model"), response=text)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        st = "refused" if any(s in msg.lower() for s in ("refus", "content_filter", "safety")) else "error"
        rec.update(status=st, blocks=[], error=msg[:500])
    rec["sec"] = round(time.time() - t0, 1)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ids", default=None, help="optional file with one record_id per line (subset, in order)")
    ap.add_argument("--model", default="gpt-6.1-sol")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--coord", choices=("norm", "pixel"), default="norm")
    ap.add_argument("--key", default="main")
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = {r["record_id"]: r for r in map(json.loads, open(a.manifest, encoding="utf-8"))}
    ids = [x.strip() for x in open(a.ids, encoding="utf-8") if x.strip()] if a.ids else list(rows)
    done = set()
    if Path(a.out).exists():
        for line in open(a.out, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") in ("ok", "empty"):
                done.add(r["record_id"])
    todo = [rows[i] for i in ids if i not in done]
    print(f"[{a.model}/{a.effort}/{a.coord}] todo {len(todo)} of {len(ids)}", flush=True)
    t0, counts = time.time(), {}
    with open(a.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.concurrency) as ex:
        futs = [ex.submit(run_one, r, a.model, a.effort, a.coord, a.max_tokens, a.timeout, a.key) for r in todo]
        for i, fu in enumerate(as_completed(futs), 1):
            rec = fu.result()
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            with _lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} {counts} {time.time() - t0:.0f}s", flush=True)
    print("LLM_BOXES_DONE", json.dumps(counts), flush=True)


if __name__ == "__main__":
    main()
