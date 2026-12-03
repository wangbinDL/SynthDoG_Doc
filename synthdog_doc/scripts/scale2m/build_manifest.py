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
    (out / "README.md").write_text(readme(man), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("pages_rendered", "pages_dropped", "pages_kept")}),
          "waves", len(rows), "min lang", min(by_lang.values()), "max lang", max(by_lang.values()))


TYPE_ZH = {"paper_single": "单栏论文", "paper_double": "双栏论文", "exam": "试卷", "ppt": "PPT", "report": "研报",
           "textbook": "教材", "magazine": "杂志", "newspaper": "报纸", "book": "书籍"}


def readme(m):
    la, lb = m["lanes"]["fullA"], m["lanes"]["fullB"]
    reuse = {k: (v["paragraph_reuse"] or {}).get("dup_para_share") for k, v in m["lanes"].items()}
    cells = sorted(m["pages_by_lang_type"].items(), key=lambda kv: kv[1])
    wave_lines = "\n".join(f"| {w['wave']} | {w['run']} | {w['pages']:,} | {w['pages_kept']:,} | `{w['root']}` |"
                           for w in m["waves"])
    type_lines = " | ".join(f"{TYPE_ZH[t]} {n:,}" for t, n in m["pages_by_type"].items())
    lang_lines = " | ".join(f"{lg} {n:,}" for lg, n in m["pages_by_lang"].items())
    return f"""# SynthDoG-Doc 2M（20 种语言 × 9 类文档，仅限内部使用）

合成文档 OCR / 版面训练数据。每页是一张渲染后的文档图片（经过电子、扫描、手机翻拍三种成像模拟之一），附带 OmniDocBench
格式的版面与文字标注，以及 Markdown 文本。

- **规模**：渲染 {m['pages_rendered']:,} 页，剔除 {m['pages_dropped']:,} 页，**可用 {m['pages_kept']:,} 页**，共 {len(m['waves'])} 批。
- **语言（20）**：{lang_lines}
- **文档类型（9）**：{type_lines}
- **生成代码**：`{m['code']}`（分支 feat/scale-2m，commit {m['code_commit']}）；运行记录 `/data/synthdog-doc/scale-2m/PROGRESS.md`

## 内容来源
- **内容包**（论文、试卷、PPT、研报、教材、杂志专题）：大模型按选题种子新写。论文用 DeepSeek v4.1 flash，其余用 GPT-6.1 Sol（mid
  key 的 4 条路由）。论文和研报的图表由 Sol 补充。
- **新闻**：FineWeb-2 各国新闻站点和 C4 realnewslike 的真实报道。正文段落保持原文，Sol 只生成标题、导语、栏目等，并剔除非正文段落。
- **书籍正文**：FinePDFs 真实 PDF 正文（已剔除垃圾 SEO 文档）。
- **配图**：in_house_book 图像裁片。新闻和杂志的配图由 Sol 严格按内容挑选，图注由 Sol 按图片实际内容用页面语言写，属于 OCR 标注文本。

## 不复用与评测隔离
- 每个内容包、每篇新闻、每篇书籍正文只印一次。跨批账本校验结果（两条车道的语言互不重叠；下列计数都包含演练和金丝雀批次，两条车道的数字不能相加）：A 车道内容包 {la['ledger']['packs_printed']:,} 个、新闻 {la['ledger']['stories_printed']:,} 篇；
  B 车道内容包 {lb['ledger']['packs_printed']:,} 个、新闻 {lb['ledger']['stories_printed']:,} 篇。一个内容包出现在两份文档、一篇新闻出现在两页的情况都是 0。
- 与真实评测集（evalset v1）逐段比对：80 字符以上、非模板文字的段落命中数为 A 车道 {la['eval_hits_real_v1']}、B 车道 {lb['eval_hits_real_v1']}。
  真实评测集的文档也已从新闻池和书籍正文池中排除。
- 段落重复率（长段落规范化后，在同一语言的另一页上也出现过的比例；统计范围是该车道全部批次加演练、金丝雀批次）：A 车道 {reuse['fullA']:.2%}，B 车道 {reuse['fullB']:.2%}。
  主要来自试卷说明、研报免责声明等固定文字，按约定不设上限，只做监控。

## 目录与格式
每批一个根目录，页面在 `shards/*.parquet` 里（zstd 压缩，每个 row group 64 行）。字段如下：

| 字段 | 说明 |
|---|---|
| name | 页名，`<类型>__<语言>__v7__c<分片>-<文档>_p<页>`。**不同批次之间页名会重复，全局唯一标识是“批次 + 页名”** |
| doc_type / lang | 文档类型 / 语言代码 |
| branch | 成像方式：digital / scan / photo |
| width / height | 图片尺寸（像素） |
| image | JPEG 字节（质量 93） |
| odb | OmniDocBench 格式标注（JSON 字符串）：layout_dets 含类别、四点多边形、文字、阅读顺序；page_info 含语言、版式、特殊问题 |
| markdown | 整页 Markdown 文本 |
| meta | 生成元数据（JSON 字符串）：版式参数、成像参数、内容来源编号等 |

```python
import json, pyarrow.parquet as pq
drop = {{(d["wave"], d["name"]) for d in map(json.loads, open("drop_pages.jsonl"))}}
for row in pq.read_table("<root>/shards/<file>.parquet").to_pylist():
    if ("<wave>", row["name"]) in drop:
        continue
    gt = json.loads(row["odb"])          # row["image"] 是 JPEG 字节
```

## 剔除清单 `drop_pages.jsonl`
共 {m['pages_dropped']:,} 页，都在 w01 / w02（演练批）：
- `photo_with_text`：配图里本身带文字，而文字不在标注里。图片池的文字标记是演练之后才加的，所以只有这两批有这个问题。
- `spam_book_document`：书籍正文是垃圾 SEO 文档（仿冒品等），垃圾过滤也是演练之后才加的。

## 已知情况
- 每批按“语言 × 类型”核对印出率，所有批次都高于 80% 的拦截线。长期偏低的格子：简中双栏论文和杂志每批 92%–95%，泰语书籍 91%–97%。
  原因是版面排不满，不是内容不够。
- 页数最少的 5 个格子：{', '.join(f'{k} {v:,}' for k, v in cells[:5])}（每格目标约 {round(sum(m['pages_by_lang_type'].values()) / 180):,} 页）。
- 试卷撞题（新题和已印题近似）在后期批次达到约 25%–30%。撞题的题目会改写，改写后仍相近的删掉，剩下不到 60% 的整份试卷剔除；
  不会印出撞题。
- 缺失分片：w02 有 4 个空试卷分片（演练期的旧问题）；b12 有 1 个研报分片因越南语研报供给不足在排版时为空。

## 各批次

| 批次 | 来源 | 渲染页数 | 剔除后 | 根目录 |
|---|---|---:|---:|---|
{wave_lines}
"""



if __name__ == "__main__":
    main()
