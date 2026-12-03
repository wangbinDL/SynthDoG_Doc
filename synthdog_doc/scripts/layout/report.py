"""Run every layout-box comparison and write one summary (JSON + Markdown tables) for the review and the portal.

  python3 report.py            # reads results/*.jsonl, writes results/summary.json and results/summary.md
"""
import collections
import json
import os
import random
import subprocess
import sys

R = os.environ.get("LAYOUTBOX_RESULTS", "/data/synthdog-doc/layoutbox-1129/results")
S = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(args):
    print("+", " ".join(args[:6]), "...", flush=True)
    subprocess.run([PY, *args], check=True, stdout=subprocess.DEVNULL)


def boot(pp_path, a, b, keys=("tp50", "n_gt", "n_pred"), n=1000, seed=7):
    """paired page bootstrap of the F1@0.5 difference a - b (same pages)."""
    rows = collections.defaultdict(dict)
    for line in open(pp_path, encoding="utf-8"):
        r = json.loads(line)
        rows[r["record_id"]][r["system"]] = r
    pages = [p for p, v in rows.items() if a in v and b in v]
    rng = random.Random(seed)

    def f1(sel, sysn, tpk):
        tp = sum(rows[p][sysn][tpk] for p in sel)
        g = sum(rows[p][sysn]["n_gt"] for p in sel)
        q = sum(rows[p][sysn]["n_pred"] for p in sel)
        return 2 * tp / (g + q) if g + q else 0.0
    out = {}
    for tpk in ("tp50", "tp75"):
        base = f1(pages, a, tpk) - f1(pages, b, tpk)
        ds = []
        for _ in range(n):
            sel = [pages[rng.randrange(len(pages))] for _ in pages]
            ds.append(f1(sel, a, tpk) - f1(sel, b, tpk))
        ds.sort()
        out[tpk.replace("tp", "F1_")] = {"diff": round(base, 4), "ci95": [round(ds[int(0.025 * n)], 4),
                                                                         round(ds[int(0.975 * n)], 4)]}
    out["pages"] = len(pages)
    return out


def main():
    os.chdir(R)
    m = f"{R}/syn1980_manifest.jsonl"
    run([f"{S}/box_metrics.py", "--gt", "syn", "--manifest", m, "--pred", "MinerU:blocks:mineru_syn1980_all.jsonl",
         "--pred", "PP:pp:pp_syn1980.jsonl", "--group", "subset", "--group", "script", "--group", "branch",
         "--group", "doc_type", "--out", "m_syn_all.json", "--per-page", "pp_syn_all.jsonl"])
    run([f"{S}/box_metrics.py", "--gt", "syn", "--manifest", m, "--ids", "sol_syn_ids.txt",
         "--pred", "MinerU:blocks:mineru_syn1980_all.jsonl", "--pred", "PP:pp:pp_syn1980.jsonl",
         "--pred", "Sol:sol:sol_high_syn.jsonl", "--group", "subset", "--group", "script", "--group", "branch",
         "--group", "doc_type", "--out", "m_syn_sol.json", "--per-page", "pp_syn_sol.jsonl"])
    run([f"{S}/box_metrics.py", "--gt", "odb", "--pred", "MinerU:blocks:mineru_odb1651.jsonl",
         "--pred", "PP:pp:pp_odb1651.jsonl", "--group", "source", "--group", "language",
         "--out", "m_odb_all.json", "--per-page", "pp_odb_all.jsonl"])
    run([f"{S}/box_metrics.py", "--gt", "odb", "--ids", "sol_odb_ids.txt", "--pred", "MinerU:blocks:mineru_odb1651.jsonl",
         "--pred", "PP:pp:pp_odb1651.jsonl", "--pred", "Sol:sol:sol_high_odb.jsonl", "--group", "source",
         "--out", "m_odb_sol.json", "--per-page", "pp_odb_sol.jsonl"])
    run([f"{S}/agreement.py", "--manifest", m, "--ref", "mineru:mineru_syn1980_all.jsonl",
         "--cand", "mineru_layout_only:blocks:mineru_layoutonly_syn1980.jsonl", "--out", "agree_syn_layoutonly.json"])
    run([f"{S}/box_metrics.py", "--gt", "odb", "--odb-json", "/data/synthdog-doc/evalset/pages/omnidocbench_gt.json",
         "--pred", "MinerU:blocks:mineru_real1883.jsonl", "--pred", "PP:pp:pp_real1883.jsonl", "--group", "script",
         "--group", "source", "--group", "born_digital", "--out", "m_real_all.json", "--per-page", "pp_real_all.jsonl"])
    run([f"{S}/agreement.py", "--manifest", m, "--ref", "mineru:mineru_syn1980_all.jsonl", "--cand", "A:amode",
         "--cand", "D:dmode", "--cand", "D_pad:dpad", "--cand", "PP:pp:pp_syn1980.jsonl", "--out", "agree_syn_all.json",
         "--dump-d", "d_syn1980.jsonl"])
    run([f"{S}/agreement.py", "--manifest", m, "--ref", "mineru:mineru_syn1980_all.jsonl", "--ids", "sol_syn_ids.txt",
         "--cand", "A:amode", "--cand", "D:dmode", "--cand", "D_pad:dpad", "--cand", "PP:pp:pp_syn1980.jsonl",
         "--cand", "Sol:blocks:sol_high_syn.jsonl", "--out", "agree_syn_sol.json"])
    run([f"{S}/mineru_conventions.py", "--manifest", m, "--mineru", "mineru_syn1980_all.jsonl",
         "--out", "mineru_conventions.json"])
    summ = {"boot": {
        "syn_all MinerU-PP": boot("pp_syn_all.jsonl", "MinerU", "PP"),
        "syn_sol Sol-MinerU": boot("pp_syn_sol.jsonl", "Sol", "MinerU"),
        "syn_sol Sol-PP": boot("pp_syn_sol.jsonl", "Sol", "PP"),
        "odb_all MinerU-PP": boot("pp_odb_all.jsonl", "MinerU", "PP"),
        "odb_sol Sol-MinerU": boot("pp_odb_sol.jsonl", "Sol", "MinerU"),
        "real_all MinerU-PP": boot("pp_real_all.jsonl", "MinerU", "PP"),
    }}
    for f in ("m_syn_all", "m_syn_sol", "m_odb_all", "m_odb_sol", "m_real_all", "agree_syn_all", "agree_syn_sol",
              "agree_syn_layoutonly",
              "mineru_conventions"):
        summ[f] = json.load(open(f"{f}.json", encoding="utf-8"))
    json.dump(summ, open("summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summ["boot"], indent=1))


if __name__ == "__main__":
    main()
