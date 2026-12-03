"""Page -> Markdown predictions from gateway VLMs (GPT-6-Astra, GPT-6.1-Sol, Claude Opus 5.5, ...).

One request per page with the multilingual OmniDocBench-style prompt below; resumable (completed model outcomes
are skipped); every row keeps status, stop reason, token usage and latency so refusal / truncation rates and cost can
be reported next to the scores.

  python3 scripts/bench_api.py --images /data/synthdog-doc/bench/bench900/images \
      --manifest /data/synthdog-doc/bench/bench900/manifest.jsonl --model gpt-6.1-sol --effort medium \
      --out /data/synthdog-doc/bench/runs/bench900/raw/gpt-6.1-sol.jsonl --concurrency 8

Output rows: {"record_id": "<image file>", "model", "status": ok|empty|truncated|refused|error, "response", "stop",
"usage", "sec", "error"}; feed them to docparse.evaluate.to_markdown and odb-eval's jsonl_to_md.py.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthdog_doc import llm  # noqa: E402

PROMPT = """Convert this document image to Markdown. Follow these rules exactly and output nothing else:

1. Transcribe all text exactly as printed, in its original language and script. Do NOT translate, summarize or \
correct it; keep the digits as printed (e.g. Arabic-Indic or Devanagari digits stay as they are).
2. Headings: prefix with `# `.
3. Body text: plain paragraphs, separated by a blank line.
4. Tables: output as HTML, `<table><tr><td>…</td></tr></table>`. Do NOT use Markdown pipe tables. Do NOT flatten a \
table into running text.
5. Display formulas: wrap in `$$` on their own lines. Inline formulas: `$…$`.
6. Figures, charts, photos, seals: output NOTHING for them. Do NOT describe the image content. (Captions and \
footnotes ARE text — transcribe them normally.)
7. Headers, footers, page numbers: omit.
8. Follow human reading order. For multi-column layouts finish one column before starting the next: left column \
first for left-to-right scripts, right column first for right-to-left scripts (Arabic, Urdu, Persian, Hebrew).

Output only the Markdown."""

_lock = threading.Lock()


def classify_error(msg):
    m = msg.lower()
    if any(marker in m for marker in ("model refused", "stop=refusal", "content_filter",
                                     "content filtering", "stop=blocked", "safety")):
        return "refused"
    if "max_tokens" in m or "length" in m:
        return "truncated"
    if "empty response" in m:
        return "empty"
    return "error"


def transient_error(message):
    """Recognize transport/service errors without reopening terminal refusals."""
    m = message.lower()
    if classify_error(message) != "error" or "http 403" in m or "http 401" in m:
        return False
    return any(v in m for v in ("http 429", "http 500", "http 502", "http 503", "http 504",
                                "timed out", "timeout", "connection reset", "connection refused",
                                "urlerror", "concurrency limit", "serviceunavailableexception")) or (
        "upstream_error" in m and "upstream request failed" in m)


def run_one(img, model, effort, max_tokens, timeout, key="main"):
    t0 = time.time()
    try:
        text, meta = llm.call(model, PROMPT, images=[img], max_tokens=max_tokens, effort=effort,
                              timeout=timeout, retries=3, key=key)
        stop = meta.get("stop")
        if str(stop).lower() in llm.REFUSAL_STOPS:
            status = "refused"
        elif stop in ("max_tokens", "length", "MAX_TOKENS"):
            status = "truncated"
        elif stop in ("stop", "end_turn", "stop_sequence", "STOP"):
            status = "ok"
        else:
            status = "error"
        return {"status": status, "response": text, "stop": stop, "usage": meta.get("usage"),
                "reported_model": meta.get("model"), "sec": round(time.time() - t0, 1),
                "image_preprocessing": meta.get("image_preprocessing"),
                "retryable": False}
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        status = classify_error(msg)
        transient = transient_error(msg)
        return {"status": status, "response": "", "error": msg[:500], "sec": round(time.time() - t0, 1),
                "retryable": status == "error" and transient}


def page_inputs(manifest, image_root):
    """Keep official image names and extensions; legacy manifests contain only name."""
    rows = []
    for line in Path(manifest).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        image = row.get("image_path") or row.get("image") or (row["name"] + ".jpg")
        path = Path(image)
        if not path.is_absolute():
            path = Path(image_root) / path
        rows.append((path.name, str(path)))
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError("duplicate image record_id in benchmark manifest")
    return rows


def is_image_request_error(row):
    error = row.get('error', '').lower()
    return row.get('status') == 'error' and 'http 400' in error and any(
        marker in error for marker in ('image dimensions exceed', 'image exceeds 10 mb maximum'))


def completed_ids(out, repair_image_errors=False, repair_transient_errors=False, max_attempts=3):
    done = set()
    attempts = {}
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            rid = row["record_id"]
            attempts[rid] = attempts.get(rid, 0) + 1
            if (row.get("status") in ("ok", "truncated", "refused", "empty")
                    or classify_error(row.get("error", "")) == "refused"):
                done.add(rid)
                continue
            if repair_image_errors and is_image_request_error(row):
                continue
            if repair_transient_errors and transient_error(row.get("error", "")):
                continue
            if row.get("status") in ("ok", "truncated", "refused", "empty") or row.get("retryable") is False:
                done.add(rid)
    done.update(rid for rid, count in attempts.items() if count >= max_attempts)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--manifest", required=True, help="manifest.jsonl with a 'name' per page (image = <name>.jpg)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--max-tokens", type=int, default=16000)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="main", help="modelproxy key profile (main / mid / post)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--repair-image-errors", action="store_true",
                    help="Repair only previous HTTP 400 image-size errors; never retry a model refusal.")
    ap.add_argument("--repair-transient-errors", action="store_true",
                    help="Reclassify explicit service-unavailable/upstream-error records; refusals remain terminal.")
    a = ap.parse_args()

    pages = page_inputs(a.manifest, a.images)
    if a.limit:
        pages = pages[:a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = completed_ids(out, repair_image_errors=a.repair_image_errors,
                         repair_transient_errors=a.repair_transient_errors)
    todo = [(name, path) for name, path in pages if name not in done]
    print(f"{a.model}: {len(pages)} pages, {len(done)} completed, {len(todo)} to run", flush=True)

    t0 = time.time()
    stats = {}
    with ThreadPoolExecutor(a.concurrency) as ex:
        futs = {ex.submit(run_one, path, a.model, a.effort, a.max_tokens, a.timeout, a.key): name
                for name, path in todo}
        for k, f in enumerate(as_completed(futs), 1):
            n = futs[f]
            r = {"record_id": n, "model": a.model, "effort": a.effort, **f.result()}
            stats[r["status"]] = stats.get(r["status"], 0) + 1
            with _lock, open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            if k % 25 == 0 or k == len(todo):
                print(f"  {k}/{len(todo)} {stats} {time.time() - t0:.0f}s", flush=True)
    print("BENCH_API_DONE", a.model, stats, flush=True)


if __name__ == "__main__":
    main()
