"""Manifest of the 2M v2 dataset: the 45 v1 waves re-assembled under scale2m_v2 (chunks affected by the engine fixes
re-rendered, the rest linked to v1) + the books-only waves a26 / b26 (FineWeb-2 replacement book documents); pages of
garbled FinePDFs book documents dropped. Built from the v2 acceptance reports (verify_noreuse over all v2 roots of a
lane) on /data.

  python3 build_manifest_v2.py --res2 /data/synthdog-doc/scale-2m-v2 --v1 <v1 dataset dir> --drops <book_drops.jsonl>
      --minor <book_minor.jsonl> --out <dir>
Writes <out>/manifest.json, drop_pages.jsonl ({wave, name, reasons}), flag_pages.jsonl ({wave, name, flags}) and
README.md. A page is identified by wave + page name.
"""
import argparse
import collections
import json
import subprocess
from pathlib import Path

from build_manifest import CODE, DOC_TYPES, LANGS, TYPE_ZH

J = "/mnt/wangbin02-jfs/processed/synthdog_doc"
V2 = f"{J}/scale2m_v2"
BEFORE = ["w01", "w02", "w03", "w04", "w05"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res2", default="/data/synthdog-doc/scale-2m-v2")
    ap.add_argument("--v1", default="/data/synthdog-doc/scale-2m/dataset")
    ap.add_argument("--last-a", default="a26")
    ap.add_argument("--last-b", default="b28")
    ap.add_argument("--drops", required=True, help="book_drops.jsonl of book_drop_list.py over the v2 roots")
    ap.add_argument("--minor", required=True, help="book_minor.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--v1-drops", default=None, help="v1 drop list filtered to the page names that exist in the v2 roots "
                                                     "(re-rendered w01 / w02 pages can paginate differently)")
    ap.add_argument("--rerender-log", default="/data/synthdog-doc/scale-2m-v2/queue/v0/done/17_rerender_select.log")
    a = ap.parse_args()
    res2, out = Path(a.res2), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v1 = json.loads((Path(a.v1) / "manifest.json").read_text(encoding="utf-8"))
    v1w = {w["wave"]: w for w in v1["waves"]}
    va = json.loads((res2 / "fullA" / f"verify_{a.last_a}.json").read_text())
    vb = json.loads((res2 / "fullB" / f"verify_{a.last_b}.json").read_text())
    rer = {}                                  # chunks re-rendered per wave (rerender.py select log; JFS is not visible here)
    for line in open(a.rerender_log, encoding="utf-8"):
        f = line.split()
        if line.startswith("SELECT ") and len(f) >= 4 and f[2] == "chunks":
            rer[f[1]] = int(f[3])
    waves = []
    for i, w in enumerate(BEFORE):
        la, lb = va["pages_by_lang_type"][str(i)], vb["pages_by_lang_type"][str(i)]
        if la != lb:
            raise SystemExit(f"{w}: the lanes' reports disagree")
        waves.append({"wave": w, "run": v1w[w]["run"], "lt": la})
    for lane, last, v in (("fullA", a.last_a, va), ("fullB", a.last_b, vb)):
        p, n = last[0], int(last[1:])
        for k, idx in enumerate(range(6, n + 1)):
            w = f"{p}{idx:02d}"
            lt = v["pages_by_lang_type"].get(str(len(BEFORE) + k))
            if lt is None:
                raise SystemExit(f"{w}: not in {lane}'s report")
            waves.append({"wave": w, "run": lane if w in v1w else "books_v2", "lt": lt or {}})
    drops = collections.defaultdict(list)
    for x in open(a.v1_drops or Path(a.v1) / "drop_pages.jsonl", encoding="utf-8"):
        d = json.loads(x)
        drops[(d["wave"], d["name"])] += d["reasons"]
    for f in a.drops.split(","):
        for x in open(f, encoding="utf-8"):
            d = json.loads(x)
            drops[(d["wave"], d["name"])] += d["reasons"]
    flags = collections.defaultdict(list)
    for x in open(a.minor, encoding="utf-8"):
        d = json.loads(x)
        if (d["wave"], d["name"]) not in drops:
            flags[(d["wave"], d["name"])].append("book_text_minor")
    with open(out / "drop_pages.jsonl", "w", encoding="utf-8") as fh:
        for (w, n), why in sorted(drops.items()):
            fh.write(json.dumps({"wave": w, "name": n, "reasons": sorted(set(why))}, ensure_ascii=False) + "\n")
    with open(out / "flag_pages.jsonl", "w", encoding="utf-8") as fh:
        for (w, n), f in sorted(flags.items()):
            fh.write(json.dumps({"wave": w, "name": n, "flags": f}, ensure_ascii=False) + "\n")
    drop_lt = collections.Counter()
    reasons = collections.Counter()
    for (w, n), why in drops.items():
        t, lg = n.split("__")[:2]
        drop_lt[(w, f"{lg}|{t}")] += 1
        reasons.update(set(why))
    # the v2 reports were made with the drop lists (verify_noreuse --drops): their counts are the kept pages
    already = bool(va.get("pages_dropped_by_lists")) and bool(vb.get("pages_dropped_by_lists"))
    tot, kept, rows = collections.Counter(), collections.Counter(), []
    for x in waves:
        lt = collections.Counter(x["lt"])
        k = lt.copy()
        for (w, key), n in drop_lt.items():
            if w == x["wave"]:
                if already:
                    lt[key] += n
                else:
                    k[key] -= n
        tot.update(lt)
        if any(n < 0 for n in k.values()):
            raise SystemExit(f"{x['wave']}: more drops than pages in a cell")
        kept.update(k)
        rerendered = rer.get(x["wave"])
        rows.append({"wave": x["wave"], "run": x["run"], "root": f"{V2}/{x['wave']}", "pages": sum(lt.values()),
                     "pages_kept": sum(k.values()), "langs": sorted({key.split("|")[0] for key in lt}),
                     "rerendered_chunks": rerendered, "v1_root": (v1w.get(x["wave"]) or {}).get("root")})
    by_lang, by_type = collections.Counter(), collections.Counter()
    for key, n in kept.items():
        lg, t = key.split("|")
        by_lang[lg] += n
        by_type[t] += n
    lanes = {}
    for name, v, last in (("fullA", va, a.last_a), ("fullB", vb, a.last_b)):
        lanes[name] = {"report": f"{res2}/{name}/verify_{last}.json", "pages_incl_rehearsal_canary": v.get("pages"),
                       "ledger": v.get("ledger"), "paragraph_reuse": v.get("reuse_total"),
                       "render_errors": v.get("render_errors"), "missing_chunks": v.get("missing_chunks"),
                       "eval_hits_real_v1": sum((v.get("eval_hits") or {}).values())}
    try:
        commit = subprocess.run(["git", "-C", CODE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    man = {"dataset": "SynthDoG-Doc 2M v2 (no-reuse content, 20 languages x 9 document types)", "version": 2,
           "code": CODE, "code_commit": commit, "waves": rows, "pages_rendered": sum(tot.values()),
           "pages_dropped": len(drops), "drop_reasons": dict(reasons), "pages_flagged": len(flags),
           "pages_kept": sum(kept.values()), "pages_by_lang": dict(sorted(by_lang.items())),
           "pages_by_type": {t: by_type[t] for t in DOC_TYPES},
           "pages_by_lang_type": {f"{lg}|{t}": kept[f"{lg}|{t}"] for lg in LANGS for t in DOC_TYPES},
           "v1_pages_by_lang_type": v1["pages_by_lang_type"], "drop_list": "drop_pages.jsonl",
           "flag_list": "flag_pages.jsonl", "lanes": lanes}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "README.md").write_text(readme(man), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("pages_rendered", "pages_dropped", "pages_flagged", "pages_kept")}),
          "waves", len(rows), "min lang", min(by_lang.values()), "max lang", max(by_lang.values()), flush=True)


def readme(m):
    la, lb = m["lanes"]["fullA"], m["lanes"]["fullB"]
    reuse = {k: (v["paragraph_reuse"] or {}).get("dup_para_share") for k, v in m["lanes"].items()}
    cells = sorted(m["pages_by_lang_type"].items(), key=lambda kv: kv[1])
    wave_lines = "\n".join(f"| {w['wave']} | {w['run']} | {w['pages']:,} | {w['pages_kept']:,} | "
                           f"{w['rerendered_chunks'] if w['rerendered_chunks'] is not None else '—'} | `{w['root']}` |"
                           for w in m["waves"])
    type_lines = " | ".join(f"{TYPE_ZH[t]} {n:,}" for t, n in m["pages_by_type"].items())
    lang_lines = " | ".join(f"{lg} {n:,}" for lg, n in m["pages_by_lang"].items())
    rs = m["drop_reasons"]
    return f"""# SynthDoG-Doc 2M v2（20 种语言 × 9 类文档，仅限内部使用）

合成文档 OCR / 版面训练数据。每页是一张渲染出来的文档图片，经过电子版、扫描、手机翻拍三种成像模拟之一；附带 OmniDocBench 格式的版面和文字标注，以及整页 Markdown。

**v2 相对 v1 的改动**（v1 清单仍保留在 `scale2m_dataset/`）：
1. **书籍正文换源**：v1 书籍直接印 FinePDFs 的 PDF 抽取文本，非拉丁语种 80%–100% 是坏的，拉丁语种 12%–26%。坏文本包括错拆字母、OCR 假词、泰文元音拆开、中日文词内空格等。
   - 每篇已印书籍文档都由 GPT-6.1 Sol 判一遍（Gemini 抽 400 篇复核，精确率 91%）。判为系统性损坏的文档，其全部页面都剔除。
   - 新增 a26 / b26 两批纯书籍页补回，正文换成 FineWeb-2 网页长文：非新闻，先过长度、段落、垃圾过滤，再经 Sol 判定为干净的连贯正文。英文没有网页池，改用 FinePDFs 剩余文档，同样经 Sol 筛选。
2. **修复引擎后重渲染**（不调 LLM，排版计划和内容不变，退化效果重新随机）：
   - 断词处的行级标注不再把两行并成一行；
   - PPT 上看不见的文字不再进标注；
   - 试卷续页的页眉不再压住第一题。
   - 范围：8 种西文语言的全部类型，以及所有语言的 PPT、试卷、单栏论文，共约 122 万页。其余分片沿用 v1 文件（软链接）。

- **规模**：渲染 {m['pages_rendered']:,} 页，剔除 {m['pages_dropped']:,} 页，**可用 {m['pages_kept']:,} 页**，共 {len(m['waves'])} 批。
  另有 {m['pages_flagged']:,} 页标记为 `book_text_minor`：书籍正文只有零星瑕疵，保留，列在 `flag_pages.jsonl`。
- **语言（20）**：{lang_lines}
- **文档类型（9）**：{type_lines}
- **生成代码**：`{m['code']}`，分支 feat/scale-2m，commit {m['code_commit']}。运行记录：`/data/synthdog-doc/scale-2m-v2/PROGRESS.md`

## 不复用与评测隔离
- v2 的每条车道各对全部根目录重新做一次账本校验。两条车道的计数都包含演练批和金丝雀批，不能相加。
  - A 车道：内容包 {la['ledger']['packs_printed']:,} 个、新闻 {la['ledger']['stories_printed']:,} 篇。
  - B 车道：内容包 {lb['ledger']['packs_printed']:,} 个、新闻 {lb['ledger']['stories_printed']:,} 篇。
  - 同一内容包出现在两份文档、同一新闻出现在两页：都是 {la['ledger'].get('packs_in_two_documents', '—')} / {la['ledger'].get('stories_on_two_pages', '—')}（A）、{lb['ledger'].get('packs_in_two_documents', '—')} / {lb['ledger'].get('stories_on_two_pages', '—')}（B）。
- 与真实评测集 v1 比对 80 字符以上的非模板段落：命中 A {la['eval_hits_real_v1']}、B {lb['eval_hits_real_v1']}。
  替换书籍文档也排除了评测集文档，并与评测集和已印内容做过段落近重比对。
- 段落重复率：A {reuse['fullA']:.2%}，B {reuse['fullB']:.2%}。

## 剔除与标记
- `drop_pages.jsonl`：共 {m['pages_dropped']:,} 页。按原因：{', '.join(f'{k} {v:,}' for k, v in sorted(rs.items()))}。
  - `book_text_garbled`：书籍正文来自系统性损坏的 FinePDFs 文档。
  - `printed_twice_after_rerender`：重渲染改变了某批能排进的内容。v1 中某批没印上、已结转到后一批印出的条目，在 v2 重渲染时又被前一批印上；所以保留后一批的那次，剔除前一批的页。绝大部分在 w02：它是演练批，原先用的是早期代码。
  - `photo_with_text`、`spam_book_document`：只出现在演练批 w01、w02，规则与 v1 相同，按内容在 v2 页面上重新判定。
    - “页面印出的内容包或新闻带有被文字过滤拒绝的配图”“页面印出垃圾书籍文档”这两条都按内容判；
    - 不沿用 v1 的页名名单，因为重渲染后分页变了。
    - 同一规则在 v1 页面上重算，结果与 v1 名单完全一致。
- `flag_pages.jsonl`：`book_text_minor`，书籍正文只有个别瑕疵，保留。

## 目录与格式
与 v1 相同：每批的根目录下有 `shards/*.parquet`，字段为 name、doc_type、lang、branch、width、height、image、odb、markdown、meta。
**全局唯一标识是“批次 + 页名”。** 根目录统一在 `{V2}/<批次>`；未重渲染的分片是指向 v1 文件的软链接。

## 已知情况
- 页数最少的 5 个格子：{', '.join(f'{k} {v:,}' for k, v in cells[:5])}。
- 引擎修复后仍有极少数遗留：中文论文标题框偏到空白处、泰文稿件页码压在关键词行上。金丝雀 370 页里各 1 例，v1 中同样存在。

## 各批次

| 批次 | 来源 | 渲染页数 | 剔除后 | 重渲染分片 | 根目录 |
|---|---|---:|---:|---:|---|
{wave_lines}
"""


if __name__ == "__main__":
    main()
