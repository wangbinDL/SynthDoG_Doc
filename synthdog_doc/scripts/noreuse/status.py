"""One-screen status of the no-reuse pilot (content library, LLM jobs, render, verification, spend).

  python3 status.py            # human-readable lines; numbers are read from the files, nothing is estimated
"""
import glob
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("SDD_CONTENT_DIR", "/data/synthdog-doc/content_v2")
sys.path.insert(0, "/data/code/ocr/synthdog-noreuse/synthdog_doc")
from synthdog_doc import corpus as C  # noqa: E402

R = Path("/data/synthdog-doc/content_v2")
P = Path("/data/synthdog-doc/packs-1129")
LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it".split(",")
TARGET = {"paper": 69, "exam": 60, "ppt": 18, "report": 49, "lesson": 56, "feature": 38}
PRICE = {"sol": (1.25e-6, 10e-6), "ds": (0.3e-6, 1.2e-6)}   # USD / token, public-list magnitudes (judge_bakeoff.py)


def cost(u, model):
    p = PRICE["ds" if "deepseek" in (model or "") else "sol"]
    u = u or {}
    return u.get("prompt_tokens", 0) * p[0] + u.get("completion_tokens", 0) * p[1]


def rows(path):
    out = []
    if Path(path).exists():
        for x in open(path, encoding="utf-8"):
            try:
                out.append(json.loads(x))
            except ValueError:
                pass
    return out


def main():
    spend = Counter()
    print(f"== {time.strftime('%Y-%m-%d %H:%M')}")
    # packs
    tot, short, models = Counter(), [], Counter()
    for k, n in TARGET.items():
        for lg in LANGS:
            rs = rows(R / lg / f"{k}.jsonl")
            tot[k] += len(rs)
            if len(rs) < n:
                short.append(f"{lg}/{k}:{len(rs)}/{n}")
            for r in rs:
                spend["packs"] += cost(r.get("_usage"), r.get("_model"))
                if k == "paper":
                    models["DeepSeek" if "deepseek" in (r.get("_model") or "") else "Sol"] += 1
    for f in glob.glob(str(P / "rejected_v2.1/*/*.jsonl")):
        spend["packs"] += sum(cost(r.get("_usage"), r.get("_model")) for r in rows(f))
    for f in glob.glob(str(P / "fail_logs/*")) + glob.glob(str(R / "*/_fail_*")):
        try:
            m = json.loads(open(f, encoding="utf-8").readline())
            spend["packs"] += cost(m.get("usage"), m.get("model"))
        except (ValueError, OSError):
            pass
    print("packs", " ".join(f"{k}={tot[k]}/{n * 20}" for k, n in TARGET.items()),
          f"total={sum(tot.values())}/{sum(TARGET.values()) * 20}", "short:", short or "none",
          "paper_models:", dict(models))
    # news
    ed, us = 0, {}
    for lg in LANGS:
        rs = rows(R / lg / "news.jsonl")
        ed += len(rs)
        spend["news_edit"] += sum(cost(r.get("_usage"), r.get("_model")) / (r.get("_batch") or 1) for r in rs)
        us[lg] = len(C.pack_index(lg, "news"))
    print(f"news edited={ed} usable={sum(us.values())} min_lang={min(us, key=us.get)}:{min(us.values())}")
    # photos / enrichment
    for k in ["ppt", "feature", "lesson", "news"]:
        n_items = len(us) and (sum(us.values()) if k == "news" else sum(len(rows(R / lg / f"{k}.jsonl")) for lg in LANGS))
        last = {}
        for lg in LANGS:
            for d in rows(R / lg / f"{k}_photos.jsonl"):
                last[(lg, d["_idx"])] = d
                spend["photos"] += cost(d.get("_usage"), "sol")
        print(f"photos {k}: assigned={len(last)} of_items={n_items} with_photo={sum(1 for d in last.values() if d.get('photos'))}")
    for k in ["paper", "report"]:
        ok = n = 0
        for lg in LANGS:
            pids = {r["_idx"]: r.get("_pid") for r in rows(R / lg / f"{k}.jsonl")}
            n += len(pids)
            for d in rows(R / lg / f"{k}_x.jsonl"):
                spend["enrich"] += cost(d.get("_usage"), "sol")
            ok += len({d["_idx"] for d in rows(R / lg / f"{k}_x.jsonl") if d.get("_pid") in (None, pids.get(d["_idx"]))})
        print(f"enrich {k}: {ok}/{n}")
    # render
    for f in sorted(glob.glob(str(P / "logs/pilot_gen_p*.txt"))):
        prog = [x for x in open(f, encoding="utf-8", errors="replace") if x.startswith(("progress", "GEN_DONE"))]
        print("render", Path(f).stem, prog[-1].strip() if prog else "started")
    ver = P / "results/verify_v1.json"
    if ver.exists():
        v = json.loads(ver.read_text())
        print("verify", json.dumps({k: v.get(k) for k in ("pages", "missing_chunks", "pages_short_of_budget",
                                                         "render_errors", "ledger", "reuse_total")}, ensure_ascii=False))
    # jobs
    try:
        tm = subprocess.run(["tmux", "list-sessions"], capture_output=True, text=True).stdout
        print("tmux", [re.match(r"[^:]+", x).group(0) for x in tm.splitlines() if x.startswith("sdd_")])
    except OSError:
        pass
    print("spend_usd", {k: round(v, 1) for k, v in spend.items()}, "total", round(sum(spend.values()), 1))


if __name__ == "__main__":
    main()
