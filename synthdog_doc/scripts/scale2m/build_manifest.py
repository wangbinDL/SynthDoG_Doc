"""Manifest of the 2M SynthDoG-Doc dataset (scale-up run, 2026-11-30 / 12-01): every rendered wave with its JFS root
and page counts, totals per language x document type, the pages to drop, and per-lane checks -- built from the run's
acceptance reports on /data (the workspace does not see JFS).

  python3 build_manifest.py --res /data/synthdog-doc/scale-2m --last-a a25 --last-b b25 --out <dir>
Writes <out>/manifest.json, <out>/drop_pages.jsonl (wave, page name, reason) and <out>/README.md.
The two lanes' final reports (fullA/verify_<last-a>.json, fullB/verify_<last-b>.json) each cover the rehearsal and
canary waves (tags 0-4) and the lane's own waves (tags 5..); a page is identified by wave + page name.
"""
import argparse
import collections
import json
import subprocess
from pathlib import Path

J = "/mnt/wangbin02-jfs/processed/synthdog_doc"
BEFORE = [("w01", f"{J}/scale2m_rehearsal/w01"), ("w02", f"{J}/scale2m_rehearsal/w02"),
          ("w03", f"{J}/scale2m_canary/w03"), ("w04", f"{J}/scale2m_canary/w04"), ("w05", f"{J}/scale2m_canary/w05")]
DOC_TYPES = ["paper_single", "paper_double", "exam", "ppt", "report", "textbook", "magazine", "newspaper", "book"]
LANGS = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it".split(",")
CODE = "/data/code/ocr/synthdog-noreuse/synthdog_doc"


def lane_waves(res, lane, last):
    p = last[0]
    n = int(last[1:])
    return [(f"{p}{k:02d}", f"{J}/scale2m_{lane}/{p}{k:02d}", res / lane / f"gate_{p}{k:02d}.json") for k in range(6, n + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="/data/synthdog-doc/scale-2m")
    ap.add_argument("--last-a", required=True)
    ap.add_argument("--last-b", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res, out = Path(a.res), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    va = json.loads((res / "fullA" / f"verify_{a.last_a}.json").read_text())
    vb = json.loads((res / "fullB" / f"verify_{a.last_b}.json").read_text())
    waves = []
    for i, (w, root) in enumerate(BEFORE):          # the rehearsal / canary waves are in both reports: same counts
        la, lb = va["pages_by_lang_type"][str(i)], vb["pages_by_lang_type"][str(i)]
        if la != lb:
            raise SystemExit(f"{w}: the lanes' reports disagree")
        gate = res / "canary" / f"gate_{w}.json"
        waves.append({"wave": w, "root": root, "run": "rehearsal" if i < 2 else "canary", "lt": la, "gate": gate})
    for lane, last, v in (("fullA", a.last_a, va), ("fullB", a.last_b, vb)):
        for k, (w, root, gate) in enumerate(lane_waves(res, lane, last)):
            lt = v["pages_by_lang_type"].get(str(len(BEFORE) + k))
            if lt is None:
                raise SystemExit(f"{w}: not in {lane}'s report")
            waves.append({"wave": w, "root": root, "run": lane, "lt": lt, "gate": gate})
    # pages to drop: counterfeit / casino SEO book documents (rehearsal) and pages whose photos carry text (w01 / w02:
    # the photo pool's text tags came after them)
    spam = json.loads((res / "results" / "drop_pages_spam.json").read_text())
    ptext = json.loads((res / "results" / "photo_text_page_names.json").read_text())
    drops = {}
    for w in ("w01", "w02"):
        for n in (spam.get(w) or {}).get("pages") or []:
            drops.setdefault((w, n), []).append("spam_book_document")
        for n in ptext.get(w) or []:
            drops.setdefault((w, n), []).append("photo_with_text")
    with open(out / "drop_pages.jsonl", "w", encoding="utf-8") as fh:
        for (w, n), why in sorted(drops.items()):
            fh.write(json.dumps({"wave": w, "name": n, "reasons": why}, ensure_ascii=False) + "\n")
    drop_lt = collections.Counter()
    for (w, n) in drops:
        t, lg = n.split("__")[:2]
        drop_lt[(w, f"{lg}|{t}")] += 1
    tot, kept = collections.Counter(), collections.Counter()
    rows = []
    for x in waves:
        lt = collections.Counter(x["lt"])
        tot.update(lt)
        k = lt.copy()
        for (w, key), n in drop_lt.items():
            if w == x["wave"]:
                k[key] -= n
        kept.update(k)
        g = json.loads(x["gate"].read_text()) if x["gate"].exists() else {}
        rows.append({"wave": x["wave"], "run": x["run"], "root": x["root"], "pages": sum(lt.values()),
                     "pages_kept": sum(k.values()), "langs": sorted({key.split("|")[0] for key in lt}),
                     "gate_pass": g.get("pass"), "gate_warn": sorted((g.get("warn") or {}).keys())})
    by_lang, by_type = collections.Counter(), collections.Counter()
    for key, n in kept.items():
        lg, t = key.split("|")
        by_lang[lg] += n
        by_type[t] += n
    lanes = {}
    for name, v in (("fullA", va), ("fullB", vb)):
        lanes[name] = {"report": f"{res}/{name}/verify_{a.last_a if name == 'fullA' else a.last_b}.json",
                       "pages_incl_rehearsal_canary": v.get("pages"), "ledger": v.get("ledger"),
                       "paragraph_reuse": v.get("reuse_total"), "render_errors": v.get("render_errors"),
                       "missing_chunks": v.get("missing_chunks"),
                       "eval_hits_real_v1": sum((v.get("eval_hits") or {}).values())}
    try:
        commit = subprocess.run(["git", "-C", CODE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    man = {"dataset": "SynthDoG-Doc 2M (no-reuse content, 20 languages x 9 document types)", "code": CODE,
           "code_commit": commit, "waves": rows, "pages_rendered": sum(tot.values()), "pages_dropped": len(drops),
           "pages_kept": sum(kept.values()), "pages_by_lang": dict(sorted(by_lang.items())),
           "pages_by_type": {t: by_type[t] for t in DOC_TYPES},
           "pages_by_lang_type": {f"{lg}|{t}": kept[f"{lg}|{t}"] for lg in LANGS for t in DOC_TYPES},
           "drop_list": "drop_pages.jsonl", "lanes": lanes}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("pages_rendered", "pages_dropped", "pages_kept")}),
          "waves", len(rows), "min lang", min(by_lang.values()), "max lang", max(by_lang.values()))


if __name__ == "__main__":
    main()
