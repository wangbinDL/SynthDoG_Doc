"""Three-model review of the 2M dataset samples (eval_sample.py): every sampled page is scored independently by
Claude Opus 5.5, GPT-6-Astra and Gemini 4 Argon on six dimensions, plus a per-cell diversity check.

page   : the whole page (longest side 2000 px) + up to two native-resolution crops of annotated text lines with the
         annotation text. Dimensions (1-5): layout_realism, typography (script shaping, fonts, line breaking),
         language_quality (native, fluent, correct for the locale), content_coherence (headings / captions / figures /
         text belong together), imaging (capture simulation plausible, text legible), annotation_fidelity (the crops'
         ground-truth text = what is printed). Plus usable_for_training (yes / minor / no) and up to 6 flaws.
grid   : per language x type, the three sampled pages (early / middle / last wave) side by side -> template diversity
         (1-5) and whether quality drifts across waves.
Each judge's answers go to <out>/<judge>/{page,grid}.jsonl (resumable: done ids are skipped); raw text is kept.
Concurrency per judge is capped (Astra: 50 requests / minute per account; Opus / Gemini: --workers).

  python3 eval_judge.py --samples <eval>/samples.jsonl --out <eval>/judge --judges opus,astra,gemini
"""
import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from synthdog_doc import llm  # noqa: E402
from synthdog_doc.judge import GENRE, LNAME, SCRIPT_NAME  # noqa: E402

JUDGES = {"opus": ("claude-opus-5-5-pretrain", "main", "high"), "astra": ("gpt-6-astra", "main", "high"),
          "gemini": (None, "mid", "high")}
RPM = {"astra": 40}   # Astra: 50 requests / 60 s per account (all keys)
DIMS = ["layout_realism", "typography", "language_quality", "content_coherence", "imaging", "annotation_fidelity"]

PAGE_PROMPT = """You are a senior reviewer of TRAINING DATA for multilingual document parsing / OCR models. The page
below is SYNTHETIC (rendered by a document generator); judge how good it is as training data for real {lname}
({script}) documents of the genre "{genre}". Image 1 is the whole page. {crop_desc}

Score each dimension 1-5 (1 = broken / would teach a model something wrong, 2 = several obvious problems,
3 = recognizable but recurring noticeable problems, 4 = normal real-world quality with minor issues,
5 = indistinguishable from a professionally produced real document):
- layout_realism: grid, hierarchy and page furniture typical of real {genre}s from {lname}-speaking countries
- typography: fonts, {script} shaping and line breaking, justification, no overlaps / clipped or missing glyphs
- language_quality: native fluent {lname}, correct orthography and locale conventions (numerals, punctuation, dates)
- content_coherence: headings, text, figures, tables and captions belong together and make sense
- imaging: the scan / photo / digital look is plausible and the text stays legible
- annotation_fidelity: {fid_desc}

Return ONLY a JSON object:
{{"scores": {{"layout_realism": n, "typography": n, "language_quality": n, "content_coherence": n, "imaging": n,
  "annotation_fidelity": n}},
  "usable_for_training": "yes" | "minor_issues" | "no",
  "flaws": [{{"dimension": one of the six, "severity": "minor" | "major" | "blocker", "evidence": "what exactly you see"}}],
  "summary": "one sentence"}}
List at most 6 flaws, most important first."""

GRID_PROMPT = """These {n} SYNTHETIC page images are all {lname} {genre}s from one generator, taken from an early, a
middle and the last batch of a 2-million-page run (in that order). Judge them as a set of training data.
Return ONLY a JSON object:
{{"template_diversity": 1-5, "distinct_templates": integer, "quality_drift": "none" | "better" | "worse",
  "drift_evidence": "...", "repeated_elements": ["..."], "summary": "one sentence"}}
template_diversity anchors: 1 = the same template; 3 = clearly related templates; 5 = looks like different real
publishers."""

_lock = threading.Lock()


class Pace:
    def __init__(self, rpm):
        self.gap, self.next, self.lock = 60.0 / rpm, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            now = time.time()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON")
    return json.loads(m.group(0))


def ask(judge, prompt, images, pace=None):
    model, key, effort = JUDGES[judge]
    model = model or llm.gemini_model_for_key(key)
    last = None
    for attempt in range(3):
        if pace:
            pace.wait()
        try:
            text, meta = llm.call(model, prompt, images=images, max_tokens=16000, effort=effort, key=key, timeout=600)
            return parse(text), text, meta
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(5 + 10 * attempt)
    raise RuntimeError(repr(last)[:300])


def page_job(judge, s, out, pace):
    crops = [c for c in s.get("crops") or [] if Path(c["file"]).exists()]
    if crops:
        crop_desc = " ".join(f"Image {i + 2} is a native-resolution crop of the page; its ground-truth annotation text "
                             f"is: <<<{c['text']}>>>." for i, c in enumerate(crops))
        fid = "do the crops' annotation texts match exactly what is printed in the crops (every character)?"
    else:
        crop_desc = "No text crop is given."
        fid = "score 3 (no crop to check)"
    prompt = PAGE_PROMPT.format(lname=LNAME[s["lang"]], script=SCRIPT_NAME[s["lang"]], genre=GENRE[s["type"]],
                                crop_desc=crop_desc, fid_desc=fid)
    t0 = time.time()
    obj, raw, meta = ask(judge, prompt, [s["img"]] + [c["file"] for c in crops], pace)
    rec = {"id": s["id"], "judge": judge, "lang": s["lang"], "type": s["type"], "wave": s["wave"], "lane": s["lane"],
           "result": obj, "raw": raw, "sec": round(time.time() - t0, 1), "model": meta.get("model") or JUDGES[judge][0]}
    with _lock, open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def grid_image(samples, path):
    ims = [Image.open(s["img"]).convert("RGB") for s in samples]
    h = 1400
    ims = [im.resize((max(1, int(im.width * h / im.height)), h)) for im in ims]
    W = sum(im.width for im in ims) + 20 * (len(ims) - 1)
    sheet = Image.new("RGB", (W, h), "white")
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0))
        x += im.width + 20
    sheet.thumbnail((2400, 2400))
    sheet.save(path, quality=86)
    return str(path)


def grid_job(judge, cell, samples, out, tmp, pace):
    samples = sorted(samples, key=lambda s: s["wave"])
    img = grid_image(samples, tmp / f"grid__{judge}__{cell}.jpg")   # per judge: the judges run in parallel
    s0 = samples[0]
    prompt = GRID_PROMPT.format(n=len(samples), lname=LNAME[s0["lang"]], genre=GENRE[s0["type"]])
    obj, raw, meta = ask(judge, prompt, [img], pace)
    rec = {"cell": cell, "judge": judge, "lang": s0["lang"], "type": s0["type"], "lane": s0["lane"],
           "ids": [s["id"] for s in samples], "result": obj, "raw": raw}
    with _lock, open(out, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def done_ids(path, key):
    if not path.exists():
        return set()
    out = set()
    for x in open(path, encoding="utf-8"):
        try:
            out.add(json.loads(x)[key])
        except (ValueError, KeyError):
            pass
    return out


def run_judge(judge, samples, outdir, workers, do_grid):
    jd = outdir / judge
    jd.mkdir(parents=True, exist_ok=True)
    tmp = outdir / "_grid"
    tmp.mkdir(exist_ok=True)
    pace = Pace(RPM[judge]) if judge in RPM else None
    pf, gf = jd / "page.jsonl", jd / "grid.jsonl"
    todo = [s for s in samples if s["id"] not in done_ids(pf, "id")]
    cells = {}
    for s in samples:
        cells.setdefault(f"{s['type']}__{s['lang']}", []).append(s)
    gtodo = [c for c in cells if c not in done_ids(gf, "cell")] if do_grid else []
    print(f"[{judge}] pages {len(todo)} / {len(samples)}, grids {len(gtodo)} / {len(cells)}", flush=True)
    ok = fail = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(page_job, judge, s, pf, pace) for s in todo]
        futs += [ex.submit(grid_job, judge, c, cells[c], gf, tmp, pace) for c in gtodo]
        for f in as_completed(futs):
            try:
                f.result()
                ok += 1
            except Exception as e:  # noqa: BLE001
                fail += 1
                print(f"[{judge}] FAIL {e!r}"[:300], flush=True)
            if (ok + fail) % 50 == 0:
                print(f"[{judge}] progress ok={ok} fail={fail}", flush=True)
    print(f"[{judge}] JUDGE_DONE ok={ok} fail={fail}", flush=True)
    return fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judges", default="opus,astra,gemini")
    ap.add_argument("--workers", default="opus=16,astra=20,gemini=16")   # Astra errors from ~24 in flight per account
    ap.add_argument("--limit", type=int, default=0, help="first N samples only (smoke test)")
    ap.add_argument("--no-grid", action="store_true")
    a = ap.parse_args()
    samples = [json.loads(x) for x in open(a.samples, encoding="utf-8") if x.strip()]
    if a.limit:
        samples = samples[:a.limit]
    workers = {k: int(v) for k, v in (x.split("=") for x in a.workers.split(","))}
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    judges = [j for j in a.judges.split(",") if j]
    with ThreadPoolExecutor(len(judges)) as ex:   # judges in parallel (separate rate limits), pages within each
        fails = list(ex.map(lambda j: run_judge(j, samples, outdir, workers.get(j, 8), not a.no_grid), judges))
    print("EVAL_JUDGE_DONE", dict(zip(judges, fails)), flush=True)


if __name__ == "__main__":
    main()
