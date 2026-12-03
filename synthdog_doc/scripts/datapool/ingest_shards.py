"""Move platform-downloaded HF parquet shards from OSS to JFS public_data/, verify them and write READMEs.

Runs on a worker with JFS mounted:  python3 ingest_shards.py <oss_manifest.json> /mnt/wangbin02-jfs/public_data
The platform inserts hashes into file names, so files are identified by size, then renamed to the HF shard name:
  public_data/<dataset short name>/<config>/<shard>.parquet
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

man = json.load(open(sys.argv[1]))
root = Path(sys.argv[2])
fast = "/data/osworld-v2-1029/scripts/fast_oss2jfs.py"
report = []
for m in man:
    ds = m["dataset"].split("/")[1]
    dst = root / ds / m["config"] / m["shard"]
    rec = {"name": m["name"], "dataset": m["dataset"], "config": m["config"], "shard": m["shard"], "size": m["size"],
           "url": m["url"], "dst": str(dst)}
    if dst.exists() and dst.stat().st_size == m["size"]:
        rec["status"] = "exists"
    else:
        inc = root / "_incoming" / m["name"]
        t0 = time.time()
        for pre in m["prefixes"]:
            subprocess.run([sys.executable, fast, pre, str(inc), "32"], check=False)
        cand = [p for p in inc.rglob("*") if p.is_file() and p.stat().st_size == m["size"]]
        if not cand:
            rec["status"] = "size_mismatch"
            rec["found"] = [(str(p), p.stat().st_size) for p in inc.rglob("*") if p.is_file()][:5]
            report.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(cand[0]), str(dst))
        shutil.rmtree(inc, ignore_errors=True)
        rec["sec"] = round(time.time() - t0, 1)
        rec["status"] = "moved"
    try:
        md = pq.ParquetFile(str(dst)).metadata
        rec["rows"] = md.num_rows
        rec["row_groups"] = md.num_row_groups
    except Exception as e:  # noqa: BLE001
        rec["status"] = "bad_parquet"
        rec["error"] = repr(e)[:200]
    report.append(rec)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
(root / "_ingest_report_sdd.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
today = time.strftime("%Y-%m-%d")
# READMEs keep the shards of earlier ingests: table rows are merged by (config, shard), counts recomputed
counts = {}
for ds, desc in (("finepdfs", "HuggingFaceFW/finepdfs：CommonCrawl 真实 PDF 抽取全文（ODC-By），含 WARC 指针"),
                 ("fineweb-2", "HuggingFaceFW/fineweb-2：多语种网页正文（ODC-By）")):
    readme = root / ds / "README.md"
    table = {}
    if readme.exists():
        for line in readme.read_text().splitlines():
            parts = [x.strip() for x in line.strip().strip("|").split("|")]
            if line.startswith("| ") and len(parts) == 5 and parts[0] not in ("config",) and not parts[0].startswith("---"):
                table[(parts[0], parts[1])] = line
    rows = [r for r in report if r["dataset"].endswith(ds) and r.get("rows")]
    for r in rows:
        table[(r["config"], r["shard"])] = (f"| {r['config']} | {r['shard']} | {r['rows']} | {r['size'] / 1e9:.2f} | "
                                            f"{r['url']} |")
    if not table:
        continue
    counts[ds] = (len(table), len({k[0] for k in table}))
    lines = [f"# {ds}", "", f"{desc}；共 {len(table)} 个分片、{counts[ds][1]} 个语种配置", "",
             f"- 下载：经数采平台 common_file_downloader（HF commit 固定，见 url），最近一次 {today}",
             "- 用途：SynthDoG-Doc 第二阶段大规模真实文本池 / 真实评测集候选 / 2M 放大的新闻与种子", "",
             "| config | shard | rows | GB | url |", "|---|---|---|---|---|"] + [table[k] for k in sorted(table)]
    (root / ds / "README.md").write_text("\n".join(lines) + "\n")
idx = root / "README.md"
txt = idx.read_text() if idx.exists() else "# public_data\n"
for ds, what in (("finepdfs", "HF HuggingFaceFW/finepdfs，CommonCrawl 真实 PDF 全文"),
                 ("fineweb-2", "HF HuggingFaceFW/fineweb-2，多语种网页正文")):
    if ds not in counts:
        continue
    line = f"- {ds}/ — {what}，{counts[ds][0]} 个分片（{counts[ds][1]} 个语种配置），{today}"
    kept = [x for x in txt.splitlines() if not x.startswith(f"- {ds}/")]
    txt = "\n".join(kept).rstrip("\n") + "\n" + line + "\n"
idx.write_text(txt)
print("INGEST_DONE", sum(1 for r in report if r.get("rows")), "/", len(report), flush=True)
