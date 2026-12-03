"""Simplified-Chinese contamination of the zh-Hant pages: for every zh-Hant page of the lane-B waves (markdown only),
count characters of frequent simplified / traditional pairs (only one side of a pair is in each standard). A page is
flagged when it has >= 5 simplified-only characters and more simplified than traditional ones. By wave x type,
so the late waves that used the zh-Hant news pool added during the run (news_pool_v4) can be compared with the rest.
Writes <out>/zhhant.json.  Runs on a worker (JFS):  python3 eval_zhhant.py --out <dir>
"""
import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

J = Path("/mnt/wangbin02-jfs/processed/synthdog_doc")
PAIRS = ("这這 们們 说說 为為 时時 国國 会會 发發 经經 对對 个個 来來 过過 后後 学學 动動 与與 关關 现現 实實 开開 问問 长長 "
         "种種 门門 东東 车車 么麼 书書 从從 头頭 业業 区區 应應 还還 进進 机機 电電 产產 们們 见見 让讓 认認 给給 华華 "
         "报報 员員 万萬 这這 际際 务務 际際 计計 设設 总總 将將 图圖 统統 处處 达達 级級 场場 战戰 线線 记記 难難").split()
SIMP = {p[0] for p in PAIRS}
TRAD = {p[1] for p in PAIRS}


def scan(f):
    t = pq.read_table(str(f), columns=["doc_type", "markdown"]).to_pylist()
    out = defaultdict(lambda: [0, 0, 0, 0])   # type -> pages, flagged, simplified chars, traditional chars
    ex = []
    for r in t:
        md = r["markdown"] or ""
        s = sum(md.count(c) for c in SIMP)
        tr = sum(md.count(c) for c in TRAD)
        c = out[r["doc_type"]]
        c[0] += 1
        c[2] += s
        c[3] += tr
        if s >= 5 and s > tr:
            c[1] += 1
            if len(ex) < 2:
                ex.append(md[:160].replace("\n", " "))
    return f.parent.parent.name, dict(out), ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted(p for w in sorted((J / "scale2m_fullB").glob("b[0-9][0-9]")) for p in (w / "shards").glob("*__zh-Hant__*.parquet"))
    files += sorted((J / "scale2m_canary").glob("w0[345]/shards/*__zh-Hant__*.parquet"))
    print(f"shards {len(files)}", flush=True)
    by = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    examples = defaultdict(list)
    with ProcessPoolExecutor(48) as ex:
        for wave, out, exs in ex.map(scan, files, chunksize=4):
            for t, c in out.items():
                for i in range(4):
                    by[wave][t][i] += c[i]
            if exs and len(examples[wave]) < 3:
                examples[wave] += exs[:1]
    res = {}
    for w in sorted(by):
        tot = [sum(c[i] for c in by[w].values()) for i in range(4)]
        res[w] = {"pages": tot[0], "flagged": tot[1], "simp_chars": tot[2], "trad_chars": tot[3],
                  "by_type": {t: dict(zip(("pages", "flagged", "simp_chars", "trad_chars"), c)) for t, c in by[w].items()},
                  "examples": examples[w]}
        np_ = by[w].get("newspaper", [0, 0, 0, 0])
        print(f"ZHHANT {w} pages {tot[0]} flagged {tot[1]} ({100 * tot[1] / max(1, tot[0]):.2f}%) simp/trad chars "
              f"{tot[2]}/{tot[3]} newspaper flagged {np_[1]}/{np_[0]}", flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "zhhant.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("EVAL_ZHHANT_DONE", flush=True)


if __name__ == "__main__":
    main()
