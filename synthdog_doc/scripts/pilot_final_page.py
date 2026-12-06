"""Make the printable final pilot report from the signed Markdown and the live score CSV."""

import argparse
import base64
import csv
import io
from html import escape
from pathlib import Path

from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

SPLITS = ("原始 OmniDocBench", "多语言合成", "多语言真实")
PAGES = (1651, 1980, 1883)
PILOT = ("原模型", "A", "B", "C")


def build(board, final_markdown):
    links = BeautifulSoup(board, "html.parser").select(
        'a[download="synthdog-doc-scores.csv"]'
    )
    if len(links) != 1 or "18/18" not in final_markdown:
        raise ValueError(
            "the signed final report and its unique score download are required"
        )
    prefix, encoded = links[0]["href"].split(",", 1)
    if not prefix.startswith("data:text/csv;") or not prefix.endswith(";base64"):
        raise ValueError("unexpected score download")
    data = base64.b64decode(encoded, validate=True).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(data)))
    if len(rows) != 48 or any(r["状态"] != "已测" for r in rows):
        raise ValueError("cannot publish an incomplete score sheet")
    trial, refs, trial_values, ref_values = {}, {}, {}, {}
    for row in rows:
        split = row["评测集"]
        if (
            split not in SPLITS
            or int(row["评测集总页数"]) != PAGES[SPLITS.index(split)]
        ):
            raise ValueError("population does not match the comparison")
        val = float(row["综合分（0–100）"])
        if not 0 <= val <= 100 or row["评分回退或降级"] not in ("是", "否"):
            raise ValueError("invalid measured cell")
        score = f"{val:.2f}" + ("†" if row["评分回退或降级"] == "是" else "")
        if row["训练配方"] == "参考模型":
            dest, key = refs, (row["模型"], row["预测方式"], split)
            ref_values[key] = val
        else:
            recipe = next(x for x in PILOT if row["训练配方"].startswith(x))
            method = {"一阶段": "整页直出", "两阶段": "预测布局后逐块识别"}[
                row["预测方式"].split(" · ")[0]
            ]
            dest, key = trial, (recipe, method, split)
            trial_values[key] = val
        if key in dest:
            raise ValueError("duplicate score cell")
        dest[key] = score
    models = list(dict.fromkeys((m, how) for m, how, _ in refs))
    if len(models) != 8 or len(refs) != 24 or len(trial) != 24:
        raise ValueError("incomplete model coverage")
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    report = BeautifulSoup(md.render(final_markdown), "html.parser")
    tables = report.find_all("table")
    if len(tables) != 2 or len(tables[1].select("tbody tr")) != 18:
        raise ValueError("need 18 paired recipe comparisons")
    seen = set()
    for tr in tables[0].select("tbody tr"):
        label, method, *scores = [td.get_text(strip=True) for td in tr.find_all("td")]
        recipe = next(x for x in PILOT if label.startswith(x))
        if (recipe, method) in seen or scores != [
            trial[recipe, method, split] for split in SPLITS
        ]:
            raise ValueError(
                "report and CSV disagree on cell, rounding, or scorer flag"
            )
        seen.add((recipe, method))
    if len(seen) != 8:
        raise ValueError("missing final Qwen mode")
    pair_keys = set()
    for tr in tables[1].select("tbody tr"):
        pair, mode, split, delta, _, _, _ = [
            td.get_text(strip=True) for td in tr.find_all("td")
        ]
        key = (pair, mode, split)
        if key in pair_keys or pair not in ("A − B", "A − C", "C − B"):
            raise ValueError("missing, duplicated, or unknown recipe difference")
        candidate, reference = pair.split(" − ")
        expected = (
            trial_values[candidate, mode, split] - trial_values[reference, mode, split]
        )
        if not abs(float(delta) - expected) <= 0.005000001:
            raise ValueError(
                "reported recipe difference does not match unrounded scores"
            )
        pair_keys.add(key)
    report.find("h1").decompose()
    ref_html = (
        "<thead><tr>"
        + "".join("<th>" + x + "</th>" for x in ("参考模型", "原有推理方式", *SPLITS))
        + "</tr></thead><tbody>"
    )
    for model, method in models:
        cells = [model, method, *(refs[model, method, split] for split in SPLITS)]
        ref_html += (
            "<tr>" + "".join("<td>" + escape(x) + "</td>" for x in cells) + "</tr>"
        )
    ref_html += "</tbody>"
    for t in tables:
        t.wrap(report.new_tag("div", attrs={"class": "scroll"}))
    first = tables[0].parent
    split = report.new_tag("h2")
    split.string = "配方相差多少？"
    tables[1].parent.insert_before(split)
    heading = report.new_tag("h2")
    heading.string = "同配置的未微调模型与三组配方"
    first.insert_before(heading)
    # Keep the candidate fixed across datasets. Rank references before display rounding.
    ref_comparisons = []
    for ds in SPLITS:
        candidates = [k for k in refs if k[2] == ds]
        high = max(ref_values[k] for k in candidates)
        leaders = "、".join(
            f"{escape(k[0])}（{refs[k]}）" for k in candidates if ref_values[k] == high
        )
        key = ("A", "整页直出", ds)
        delta = trial_values[key] - high
        ref_comparisons.append(
            f"<li><b>{ds}</b>：A 直出 {trial[key]}；参考最高为 {leaders}。"
            f"A 减参考为 {delta:+.2f} 分。</li>"
        )
    reference_section = (
        '<section id="reference"><h2>八个参考模型</h2><p>参考模型沿用各自配置。参考榜 Qwen3.5-4B 使用英文提示和 8K 输出；试点使用中文任务提示和 16K 输出。判断微调增益请与上方同配置基线比较。</p><div class="scroll"><table>'
        + ref_html
        + '</table></div><h3>同样用 A 直出，离各套参考模型的最高分有多远？</h3><ul id="reference-gaps">'
        + "".join(ref_comparisons)
        + "</ul><p>差值按未舍入的全集分数计算。八个参考模型按各自方式推理；这里比较的是交付成绩，未做跨模型的配对显著性检验。</p></section>"
    )
    split.insert_before(BeautifulSoup(reference_section, "html.parser").section)

    def result(arm, method, ds):
        return trial[arm, method, ds]

    one, two = "整页直出", "预测布局后逐块识别"
    official, synthetic, real = SPLITS
    decisions = (
        "<aside><b>如何使用这三组结果</b>"
        f"<p>官方集：A 直出 {result('A', one, official)}、两阶段 {result('A', two, official)}；同配置未微调模型分别为 {result('原模型', one, official)}、{result('原模型', two, official)}。</p>"
        f"<p>交付真实 Markdown，优先 A 直出（{result('A', one, real)}）。A 两阶段为 {result('A', two, real)}，本轮配对区间跨过零；如果交付物还需要位置框，要另验定位。</p>"
        f"<p>模板型合成页需要分块识别时，优先 C（{result('C', two, synthetic)}）。A 两阶段为 {result('A', two, synthetic)}，B 三套集均没有可用框。暂缓每语种 10 万页扩产，先做同训练预算对照和真实页人工抽查。</p></aside>"
    )
    return PREFIX + decisions + str(report) + SUFFIX


PREFIX = """<!doctype html><html lang="zh-CN" data-theme="light"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三组最终成绩 · SynthDoG-Doc</title><script>try{document.documentElement.dataset.theme=localStorage.getItem('portal-theme-light-v1')==='dark'?'dark':'light'}catch(e){}</script>
<style>:root,:root[data-theme="light"]{color-scheme:light;--bg:#f7f8f6;--ink:#1a3030;--paper:white;--line:#cfded7;--accent:#075b49;--tint:#e4f2e8}:root[data-theme="dark"]{color-scheme:dark;--bg:#14221f;--ink:#ecf5ef;--paper:#203029;--line:#45554c;--accent:#9ae2c3;--tint:#304638}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 system-ui,sans-serif}main{max-width:1100px;margin:auto;background:var(--paper);padding:clamp(18px,4vw,54px)}h1{font-size:clamp(30px,4vw,48px);line-height:1.18}h2{margin-top:1.6em;font-size:23px}a{color:var(--accent);text-underline-offset:3px}button{background:var(--paper);color:var(--ink);border:1px solid var(--line);border-radius:6px;padding:.4em .7em;cursor:pointer;font:inherit}nav{display:flex;justify-content:space-between;align-items:center;gap:1em;flex-wrap:wrap}.links{display:flex;flex-wrap:wrap;gap:.5em 1.2em}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid var(--line);padding:8px 10px;white-space:nowrap}td{text-align:right}td:first-child,td:nth-child(2){text-align:left}th{background:var(--tint);text-align:left}aside{margin:20px 0;padding:13px 17px;border-left:4px solid var(--accent);background:var(--tint)}aside p{margin:.35em 0}footer{border-top:1px solid var(--line);margin-top:25px;padding-top:14px}@media print{nav,.links,button{display:none}.scroll{overflow:visible}body,main{padding:0;background:white;color:black}table{font-size:10px}td,th{padding:3px}tr{break-inside:avoid}}</style></head><body><main><nav><a href="../benchmark.html">← 模型评测</a><button id="theme" type="button">切换主题</button></nav>
<h1>Qwen3.5-4B 三组最终成绩</h1><p>在同一套试题上，比较模型读整页和先找框再识别两条路线。分数越高越好。</p><p class="links"><a href="model-comparison.html#examples">查看原图与同页模型输出</a><a href="../benchmark.html#score-download">下载 48 项成绩 CSV</a><a href="final-comparison.md" download>下载配对分析 Markdown</a><a href="training-inputs.html">训练数据用量</a></p>"""
SUFFIX = """<footer><a href="model-comparison.html#interpret">选择训练配方与预测方式</a> · <a href="../benchmark.html#pilot-crop-recall">实际裁块的定位召回</a></footer></main><script>document.getElementById('theme').onclick=()=>{const h=document.documentElement;h.dataset.theme=h.dataset.theme==='dark'?'light':'dark';try{localStorage.setItem('portal-theme-light-v1',h.dataset.theme)}catch(e){}};</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("benchmark", "report", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(
        build(args.benchmark.read_bytes(), args.report.read_text()), encoding="utf-8"
    )
