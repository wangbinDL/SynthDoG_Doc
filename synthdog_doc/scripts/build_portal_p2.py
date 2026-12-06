"""Phase-2 portal pages: overview, languages, data pool, benchmark, production (the real eval set has its own page,
built on branch feat/real-evalset). Static HTML in the same style as the phase-1 portal (light theme by default,
UTF-8 declared first); each page reads only local JSON summaries.

  python3 scripts/build_portal_p2.py --portal /data/synthdog-doc/portal
"""
import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path

from pilot_baseline_effects import baseline_effects_table
from pilot_crop_localization_panel import crop_recall_table
from pilot_live_progress import display_time
from pilot_recipe_table import pilot_recipe_table
from pilot_score_components import score_component_panel

D = Path("/data/synthdog-doc")
PAGES = [("p2.html", "第二阶段总览"), ("languages.html", "语言扩展"), ("datapool.html", "数据池"),
         ("train.html", "训练数据"), ("noreuse.html", "不复用内容库"), ("final2m.html", "2M 数据集"),
         ("final2m_v2.html", "2M v2"), ("benchmark.html", "模型评测"), ("evalset.html", "真实评测集"),
         ("production.html", "批量生产"), ("layout.html", "布局框"), ("synthesis.html", "合成流程")]
TYPE_ZH = {"ppt": "PPT", "exam": "试卷", "paper_single": "单栏论文", "paper_double": "双栏论文", "newspaper": "报纸",
           "magazine": "杂志", "book": "书籍", "textbook": "教材", "report": "研报"}


def e(x):
    return html.escape(str(x if x is not None else "—"))


def style_of(portal):
    s = (portal / "index.html").read_text(encoding="utf-8")
    return s[s.index("<style>"):s.index("</style>") + len("</style>")]


def page(portal, fname, title, body, extra_css=""):
    nav = "".join('<a href="{}"{}>{}</a>'.format(f, ' class="on"' if f == fname else '', t)
                  for f, t in PAGES)
    doc = f"""<!doctype html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{e(title)} · SynthDoG-Doc</title>
<script>(function(){{var t='light';try{{t=localStorage.getItem('portal-theme-light-v1')||'light'}}catch(e){{}}document.documentElement.setAttribute('data-theme',t);}})();</script>
{style_of(portal)}
<style>
table.t{{border-collapse:collapse;width:100%;font-size:13.5px;background:var(--panel)}}
table.t th,table.t td{{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}}
table.t th{{background:var(--soft);font-weight:600}}
table.t td.n{{text-align:right;font-variant-numeric:tabular-nums}}
.scroll{{overflow-x:auto}}
[id]{{scroll-margin-top:90px}}
.best{{font-weight:700;color:var(--green)}}
.weak{{color:var(--red)}}
.pill{{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;background:var(--pri-soft);color:var(--pri);margin-right:4px}}
.note{{color:var(--muted);font-size:13px}}
.thumbs{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px}}
.thumbs figure{{margin:0}} .thumbs img{{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}}
.thumbs figcaption{{font-size:12px;color:var(--muted);text-align:center}}
code{{overflow-wrap:anywhere}}
{extra_css}
</style>
</head>
<body>
<header class="top"><div class="topin">
  <div class="brand"><a href="index.html" style="text-decoration:none">SynthDoG-Doc</a></div>
  <nav id="nav">{nav}<a href="index.html">第一阶段门户</a></nav>
  <button id="themebtn" title="切换浅色 / 深色">🌓 主题</button>
</div></header>
<main>
{body}
</main>
<script>
document.getElementById('themebtn').onclick=function(){{var r=document.documentElement;var t=r.getAttribute('data-theme')==='dark'?'light':'dark';r.setAttribute('data-theme',t);try{{localStorage.setItem('portal-theme-light-v1',t)}}catch(e){{}}}};
</script>
</body>
</html>
"""
    (portal / fname).write_text(doc, encoding="utf-8")


def table(head, rows, num_cols=()):
    th = "".join(f"<th>{h}</th>" for h in head)
    trs = []
    for r in rows:
        tds = "".join(f'<td class="n">{c}</td>' if i in num_cols else f"<td>{c}</td>" for i, c in enumerate(r))
        trs.append(f"<tr>{tds}</tr>")
    return f'<div class="scroll"><table class="t"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table></div>'


def fmt(x, d=2, pct=False):
    if x is None:
        return "—"
    return f"{x * 100:.{d}f}" if pct else f"{x:.{d}f}"


def thumbs(portal, src_dir, pattern_list, sub, w=420):
    """Copy (resized) page images into portal/p2/<sub>/ and return relative paths."""
    from PIL import Image  # noqa: PLC0415
    out = portal / "p2" / sub
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for name, cap in pattern_list:
        src = Path(src_dir) / f"{name}.jpg"
        if not src.exists():
            continue
        dst = out / f"{name}.jpg"
        if not dst.exists():
            im = Image.open(src).convert("RGB")
            im.thumbnail((w, w * 2))
            im.save(dst, quality=82)
        res.append((f"p2/{sub}/{name}.jpg", cap))
    return res


# ------------------------------------------------------------------------------------------------ pages
def build_languages(portal):
    L = json.loads((D / "portal_src/languages.json").read_text())
    rows = []
    for r in L["languages"]:
        tags = (('<span class="pill">Top-15</span>' if r["top15"] else "") +
                ('<span class="pill">Top-20</span>' if r["top20"] and not r["top15"] else ""))
        rows.append([e(r["rank"] or ""), f"<b>{e(r['zh'])}</b>", e(r["en"]), e(r["native"]), e(r["code"]), e(r["script"]),
                     e(r["tier"]), e(r["speakers_m"] if r["speakers_m"] else "（与简体合计）"), e(r["finepdfs_m"]),
                     e(r["fineweb2_m"]), e(r["ppocrv5"]), tags])
    langs_tbl = table(["序", "中文名", "英文名", "本地写法", "代码", "文字系统", "分层", "使用人数（百万）",
                       "FinePDFs 文档（百万）", "FineWeb-2 文档（百万）", "PP-OCRv5 覆盖", "规模目标"], rows,
                      num_cols=(0, 7, 8, 9))
    # v7 pages from the new-language benchmark sample (first clean digital page per language x type)
    man = [json.loads(x) for x in (D / "bench/bench1080/manifest.jsonl").read_text().splitlines() if x.strip()]
    Lz = {r["code"]: r["zh"] for r in L["languages"]}
    samples = []
    for code in ["zh-Hans", "zh-Hant", "ja", "ko", "vi", "th", "en", "tr", "fa", "it", "pl", "nl"]:
        for t in ["newspaper", "paper_double", "book", "exam"]:
            cand = [m for m in man if m["lang"] == code and m["doc_type"] == t]
            pick = next((m for m in cand if m["branch"] == "digital"), cand[0] if cand else None)
            if pick:
                samples.append((pick["name"], f"{Lz.get(code, code)} · {TYPE_ZH[t]}"))
    th = thumbs(portal, D / "bench/bench1080/images", samples, "lang")
    vert = []
    th_html = "".join(f'<figure><img src="{p}" loading="lazy" alt=""><figcaption>{e(c)}</figcaption></figure>'
                      for p, c in vert + th)
    J = json.loads((D / "portal_src/judge_p2.json").read_text()) if (D / "portal_src/judge_p2.json").exists() else {}
    judge_html = ""
    if J.get("p2_r1") and J.get("p2_r2"):
        r1, r2 = J["p2_r1"], J["p2_r2"]

        def pc(x):
            return f"{x * 100:.0f}%" if x is not None else "—"
        jrows = [[f"<b>{e({'sol': 'GPT-6.1-Sol', 'opus': 'Claude Opus 5.5'}.get(j, j))}</b>", e(r2["by_judge"][j]["n_syn"]),
                  pc(r1["by_judge"][j]["fool_rate"]), f"<b>{pc(r2['by_judge'][j]['fool_rate'])}</b>",
                  pc(r2["by_judge"][j]["real_recall"])] for j in r2["by_judge"]]
        jt = table(["评委", "合成页数", "误判为真（v6）", "误判为真（v7）", "真页识别为真"], jrows, num_cols=(1, 2, 3, 4))
        trows = [[f"<b>{e(TYPE_ZH.get(t, t))}</b>", pc(r1["by_type"].get(t, {}).get("fool_rate")),
                  f"<b>{pc(v['fool_rate'])}</b>", fmt(r1["by_type"].get(t, {}).get("overall"), 2), fmt(v["overall"], 2)]
                 for t, v in r2["by_type"].items()]
        tt = table(["文档类型", "误判为真 v6", "误判为真 v7", "整体真实感 v6（1–5）", "整体真实感 v7"], trows, num_cols=(1, 2, 3, 4))
        Lz = {r["code"]: r["zh"] for r in L["languages"]}
        lrows = [[f"<b>{e(Lz.get(c, c))}</b>", pc(r1["by_lang"].get(c, {}).get("fool_rate")), f"<b>{pc(v.get('fool_rate'))}</b>",
                  fmt(r1["by_lang"].get(c, {}).get("overall"), 2), fmt(v.get("overall"), 2)] for c, v in r2["by_lang"].items()]
        lt = table(["语言", "误判为真 v6", "误判为真 v7", "整体真实感 v6", "整体真实感 v7"], lrows, num_cols=(1, 2, 3, 4))
        judge_html = f"""<section><h2>新语言盲评：v6 → v7</h2>
<p>两位评委（GPT-6.1-Sol、Claude Opus 5.5）各自独立看图，判断“真文档还是合成页”，并按版式、排印、本地习惯、内容连贯、整体真实感 1–5 分打分；每轮 12 种新语言 × 9 类，混入 26 张真实页做对照。第一轮（v6）的问题清单逐条修复后重评（v7）：货币金额、对冲句、波斯 / 泰文本地数字、试卷题号与标签、书籍脚注与插图、中日文标题断词与段末孤字。</p>
<div class="grid g2"><div>{jt}</div><div class="card"><h3>怎么读</h3><p>“误判为真”= 评委把合成页当成真实文档的比例，越高说明越像真的；“真页识别为真”是对照组，两轮都是 100%，说明评委没有乱判。Opus 比 Sol 严格得多，所以两人分开看。</p></div></div>
<div class="grid g2" style="margin-top:14px"><div>{tt}</div><div>{lt}</div></div>
<p class="note">每格样本量小（每类型 24 份评审、每语言 17~18 份），只看趋势，不做显著性结论。书籍、PPT 已接近“以假乱真”；双栏论文、研报、报纸仍容易被识破，主要扣分点是内容拼接痕迹（句子从半截开始、段落主题跳跃）和成像过于均匀。</p></section>"""
    body = f"""
<section><h1>语言扩展：从 10 种到 22 种</h1>
<p class="sub">第一阶段只覆盖去掉中英文后的 Top-10。第二阶段按“业务需要 → 真实语料够不够 → 排版能不能做好 → 使用人数”的顺序，新增 12 种，并定出开源库的 Top-15 与压测用的 Top-20。</p>
<div class="kpis"><div class="kpi"><b>22</b>支持的语言 / 书写配置</div><div class="kpi"><b>12</b>本阶段新增</div>
<div class="kpi"><b>Top-15</b>开源库每种 ≥10 万页</div><div class="kpi"><b>Top-20</b>批量压测每种 1 万页</div></div>
</section>
<section><h2>选择逻辑（通俗版）</h2>
<div class="grid g2"><div class="card"><h3>一句话</h3><p>像给团队排课题优先级：先看谁“非做不可”（中英文、中国周边、欧美发达国家、人口大国），再看“有没有米下锅”（网上有没有足够多的真实文档文本），再看“锅能不能炒”（字体、断行、从右往左等排版能不能做对），最后同档里按使用人数排。</p></div>
<div class="card"><h3>为什么不用一个打分公式</h3><p>“人数 × 稀缺度 × 可行性”这类乘法里，稀缺度高的语言往往可行性低，两项互相抵消，排出来的结果解释不清。三位评审模型（GPT-6-Astra、Gemini-4-Argon、Claude Opus 5.5）一致建议改成“门槛 + 排序”。</p></div></div>
<div class="grid g3" style="margin-top:14px">
<div class="card"><h3>门槛 1：真实语料</h3><p>FinePDFs（真实 PDF 正文）+ FineWeb-2（网页正文）里过滤后要有足够多的文档，保证每语种 10 万页不靠重复。</p></div>
<div class="card"><h3>门槛 2：字体与排版</h3><p>至少 2 个完整覆盖该文字的开源字体家族；无空格的中日泰、从右往左的波斯 / 乌尔都、叠加声调的越南文都要有对应的断行与排印规则。</p></div>
<div class="card"><h3>门槛 3：评审可控</h3><p>能用盲评 + 自动质检判断“像不像真文档”。朝鲜文因合规原因只作为韩文的内部实验变体，不进开源版。</p></div></div>
</section>
<section><h2>语言总表（中英文对照）</h2>{langs_tbl}
<p class="note">使用人数取 Ethnologue 2026（Wikipedia 表）；简繁中文按书写配置分别计数，不重复计算人口。FinePDFs / FineWeb-2 为 HF datasets-server 实测行数（2026-11-28）。下一阶段候选（T2）：{e(L["t2"])}。</p></section>
<section><h2>新语言要解决的排版问题</h2>
<div class="grid g3">
<div class="card"><h3>中日文</h3><p>按字切分、避头尾（句号逗号不出现在行首、左括号不留在行尾）、标题与短句按词断行、段末不留单字；繁中台湾 / 香港用「」；日文书籍支持竖排（从右往左的竖行）。</p></div>
<div class="card"><h3>泰文</h3><p>词与词之间没有空格：用浏览器内置的 ICU 词典（Intl.Segmenter）切词再排版，保证不在词中间断行；行高加大，避免上下叠加的元音、声调符号被切掉。</p></div>
<div class="card"><h3>韩文</h3><p>按语节（空格分隔的词）断行，不把一个词拆到两行。</p></div>
<div class="card"><h3>越南文</h3><p>统一 Unicode NFC；只用覆盖越南文全部叠加声调的字体；加大行距，框住上方声调。</p></div>
<div class="card"><h3>波斯文</h3><p>从右往左；用波斯专用码位 ی / ک、波斯数字 ۰–۹、波斯小数点与百分号。</p></div>
<div class="card"><h3>土耳其 / 波兰 / 荷兰 / 意大利 / 英文</h3><p>土耳其文大小写 i→İ、ı→I；波兰、意大利、荷兰、英文用词典断字；数字千分位、小数点、百分号按本地习惯（土耳其文写作 %25）。</p></div>
</div></section>
{judge_html}
<section><h2>新语言样张</h2><div class="thumbs">{th_html}</div></section>
"""
    page(portal, "languages.html", "语言扩展", body)


def build_datapool(portal):
    st = json.loads((D / "datapool/pool_stats_v1.json").read_text()) if (D / "datapool/pool_stats_v1.json").exists() else {}
    L = {r["code"]: r for r in json.loads((D / "portal_src/languages.json").read_text())["languages"]}
    rows, tot_pages, tot_chars = [], 0, 0
    for code in sorted(st, key=lambda c: (L.get(c, {}).get("rank") or 99, c)):
        r = st[code]
        if "error" in r:
            continue
        f, w = r["finepdfs"], r.get("fineweb", {})
        tot_pages += f["pages_kept"]
        tot_chars += f["chars_kept"] + w.get("chars_kept", 0)
        rows.append([f"<b>{e(L.get(code, {}).get('zh', code))}</b>", e(code), f"{f['docs_in']:,}", f"{f['docs_kept']:,}",
                     f"{f['docs_kept'] / max(1, f['docs_in']) * 100:.0f}%", f"{f['pages_kept']:,}",
                     f"{f['chars_kept'] / 1e6:.0f}", f"{w.get('docs_kept', 0):,}", f"{w.get('chars_kept', 0) / 1e6:.0f}"])
    tbl = table(["语言", "代码", "FinePDFs 输入文档", "保留文档", "保留率", "保留页", "页文本（百万字符）",
                 "FineWeb-2 保留文档", "网页文本（百万字符）"], rows, num_cols=(2, 3, 4, 5, 6, 7, 8))
    body = f"""
<section><h1>数据池：从“几千篇网页”到“几十万篇真实 PDF”</h1>
<p class="sub">第一阶段的正文原料是每语种几千篇网页（FineWeb-2 抽样）+ 维基百科 + 大模型内容包。要做开源的大规模文档库，第二阶段把主池换成 <b>FinePDFs</b>（CommonCrawl 抓到的真实 PDF 抽取全文，文本天然是“文档”而不是网页），网页正文只用来补新闻、杂志类版面。</p>
<div class="kpis"><div class="kpi"><b>57</b>个 HF 分片（216 GB）经数采平台下载入 JFS</div><div class="kpi"><b>{tot_pages:,}</b>已入池的真实 PDF 页</div>
<div class="kpi"><b>{tot_chars / 1e9:.1f}</b>十亿字符可用正文</div><div class="kpi"><b>{len(rows)}</b>个语种已建池</div></div></section>
<section><h2>来源与许可</h2>
<div class="grid g2"><div class="card"><h3>主池：FinePDFs（ODC-By）</h3><p>HuggingFaceFW/finepdfs，4.76 亿份文档、1732 个语种。每条记录带原始 URL、CommonCrawl WARC 文件与偏移（能取回原始 PDF）、按页切分位置、抽取方式（原生文字层 / OCR）、质量分。每语种先取 1 个分片（约 4.5 GB，数十万文档），规模不够时再加分片。</p></div>
<div class="card"><h3>补充：FineWeb-2（ODC-By）</h3><p>多语种网页正文，按国家域名 / 新闻站过滤后给报纸、杂志版面用；FinePDFs 偏少的乌尔都、孟加拉、印地用它补足。维基百科（CC BY-SA）单列，不混入开源主体。</p></div>
<div class="card"><h3>许可注意</h3><p>ODC-By 只覆盖“数据集的整理”，不转移底层文档的著作权。开源发布时：合成页面只用池中文本的片段重新排版；真实评测集分两层（可再分发文档发图像 + 标注；其余只发链接、WARC 指针和标注）。内部 crop 图片不进开源版，改用 Wikimedia Commons（CC0 / PD / CC BY）与代码重绘的图表。</p></div>
<div class="card"><h3>评测集隔离</h3><p>真实评测集的文档与合成正文同出 FinePDFs。入选评测集的 945 份文档（按文档 id 与网址）已列入剔除清单，之后生成的页面不会再用到它们的文字。注意：这条规则是 2026-11-28 核查后补上的——之前的 20 万页压测数据生成时尚未剔除，核查发现 2 份乌尔都文文档在正文池里，受影响页面见 <a href="train.html">训练数据</a> 页，训练前删除。</p></div></div></section>
<section><h2>清洗规则（每条都计数）</h2>
<div class="card"><ol>
<li><b>语种</b>：整篇语言识别结果与配置一致（中文再按简繁字形分开）。</li>
<li><b>去重</b>：duplicate_count ≤ 1。</li>
<li><b>完整</b>：is_truncated = False（CommonCrawl 截断的不要）。</li>
<li><b>扫描质量</b>：OCR 抽取的扫描件要求 OCR 质量分 ≥ 0.5。</li>
<li><b>文字纯度</b>：目标文字系统的字母占 ≥ 80%——专门拦住老式非 Unicode 字体导致的“乱码 PDF”（印地 Kruti Dev、孟加拉 Bijoy 等）。</li>
<li><b>长度</b>：≥ 500 字符；按 PDF 页边界切成页片段，每页 ≥ 300 字符（中日泰 ≥ 150）。</li>
<li><b>隐私</b>：邮箱 / 电话密度过高的通讯录、表单类整篇丢弃。</li></ol></div></section>
<section><h2>各语种入池统计</h2>{tbl}
<p class="note">一个分片的统计；产物在 JFS <code>processed/synthdog_doc/datapool/v1/&lt;语言&gt;/</code>（finepdfs_pages.parquet、fineweb_docs.parquet）。每语种 10 万合成页约需 3~8 万个不同页片段，Top-15 全部满足。</p></section>
"""
    page(portal, "datapool.html", "数据池", body)


def rank_corr(a, b):
    """Spearman rho and Kendall tau between two {model: score} dicts over their common models."""
    common = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    n = len(common)
    if n < 3:
        return None

    def ranks(d):
        order = sorted(common, key=lambda k: -d[k])
        return {k: i for i, k in enumerate(order)}
    ra, rb = ranks(a), ranks(b)
    rho = 1 - 6 * sum((ra[k] - rb[k]) ** 2 for k in common) / (n * (n * n - 1))
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            x, y = common[i], common[j]
            sgn = (a[x] - a[y]) * (b[x] - b[y])
            conc += sgn > 0
            disc += sgn < 0
    return {"spearman": rho, "kendall": (conc - disc) / (n * (n - 1) / 2), "n": n}


def partial_overall(b):
    """Bucket overall; when the bucket has no formulas or no tables, the mean of the available components with a
    '*' marker (the ODB formula needs all three)."""
    if not b:
        return None
    if b.get("overall") is not None:
        return b["overall"]
    comps = [(1 - b["text_edit"]) * 100 if b.get("text_edit") is not None else None,
             b["formula_cdm"] * 100 if b.get("formula_cdm") is not None else None,
             b["table_teds"] * 100 if b.get("table_teds") is not None else None]
    comps = [c for c in comps if c is not None]
    return (sum(comps) / len(comps), "*") if comps else None


def build_train(portal):
    import collections  # noqa: PLC0415

    def load(name, default):
        f = D / "portal_src" / name
        return json.loads(f.read_text()) if f.exists() else default
    LJ = json.loads((D / "portal_src/languages.json").read_text())["languages"]
    Lz = {r["code"]: r["zh"] for r in LJ}
    order = [r["code"] for r in sorted(LJ, key=lambda r: r["rank"] or 99)]
    V = load("prod200k_verify.json", {})
    samples = load("train_samples.json", [])
    ts = load("train_textsource.json", {})
    ov = load("train_overlap.json", {})
    prod = collections.Counter()
    for g in V.values():
        prod.update(g.get("langs") or {})
    p1 = {"hi", "es", "ar", "fr", "bn", "pt", "id", "ur", "ru", "de"}      # phase 1: 900 v6 pages, 90 in bench900
    hits = {h["name"] for h in ov.get("production_pages_with_eval_text", [])}
    hit_lang = collections.Counter(n.split("__")[1] for n in hits)
    kinds = [("paper", "论文"), ("exam", "试卷"), ("ppt", "PPT"), ("report", "研报"), ("lesson", "教材"),
             ("feature", "杂志专题"), ("news", "新闻")]

    def n_packs(lg, k):
        f = D / "content" / lg / f"{k}.jsonl"
        return sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 0
    rows, tot = [], 0
    for lg in order:
        a, b, drop = prod.get(lg, 0), (810 if lg in p1 else 0), hit_lang.get(lg, 0)
        tot += a + b - drop
        src = ts.get(lg) or {}
        pdf = src.get("finepdfs_pool", 0) / max(1, sum(src.values())) * 100 if src else None
        rows.append([f"<b>{e(Lz.get(lg, lg))}</b>", e(lg), f"{a:,}" if a else "—", f"{b:,}" if b else "—",
                     e(drop or "—"), f"<b>{a + b - drop:,}</b>" if a + b else "<span class='weak'>0</span>",
                     f"{pdf:.0f}%" if pdf is not None else "—"] + [e(n_packs(lg, k)) for k, _ in kinds])
    cnt_tbl = table(["语言", "代码", "第二阶段 v7", "第一阶段 v6（已扣评测 90 页）", "与评测集重叠需删", "可用于训练",
                     "书籍正文来自真实 PDF"] + [f"{z}包" for _, z in kinds], rows, num_cols=tuple(range(2, 14)))
    hi_paper = n_packs("hi", "paper")
    found = ov.get("eval_docs_in_pool", [])
    seen, ov_rows = set(), []
    for d in found:
        if (d["doc_id"], d["lang"]) in seen:
            continue
        seen.add((d["doc_id"], d["lang"]))
        ov_rows.append([e(Lz.get(d["lang"], d["lang"])), e(d["eval_page"]), e(d["url"][:70]),
                        "是" if d.get("used_by_production") else "否（在前 600 篇之外，未被读入）"])
    ov_tbl = table(["语言", "评测页", "原文网址", "压测时是否被读入"], ov_rows) if ov_rows else "<p class='note'>未发现重叠。</p>"
    by = {(x["lang"], x["doc_type"]): x for x in samples}
    grid = []
    for lg in order:
        cells = []
        for t in TYPE_ZH:
            x = by.get((lg, t))
            cells.append(f'<a href="p2/train/l/{x["name"]}.jpg" target="_blank"><img src="p2/train/s/{x["name"]}.jpg" '
                         f'loading="lazy" alt=""></a>' if x else "—")
        if any(c != "—" for c in cells):
            grid.append([f"<b>{e(Lz.get(lg, lg))}</b><br><span class='note'>{e(lg)}</span>"] + cells)
    grid_tbl = table(["语言"] + list(TYPE_ZH.values()), grid)
    body = f"""
<section><h1>训练数据：现在有什么、在哪里、长什么样</h1>
<p class="sub">合成训练数据目前有两批：第一阶段终版（模板 v6，10 种语言 × 9 类 × 100 页）和第二阶段压测产物（模板 v7，Top-20 语言 × 9 类 × 1,111 页）。两批都已存在 JFS 上，可以直接拿来训练；但第二批原本是为了测速度和成本，内容多样性有限（见下）。</p>
<div class="kpis"><div class="kpi"><b>{tot:,}</b>可用于训练的页（已扣评测重叠）</div><div class="kpi"><b>20</b>种语言（波兰文、荷兰文还没有训练数据）</div>
<div class="kpi"><b>9</b>类版面，每种语言约 1 万页</div><div class="kpi"><b>{((load("production.json", {}).get("run200k") or {}).get("gb") or 0):.0f} GB</b>第二批产物大小</div></div></section>
<section><h2>各语言数据量</h2>{cnt_tbl}
<p class="note">“第二阶段 v7”每种语言 = 9 类 × 1,111 页 = 9,999 页。“第一阶段 v6”是第一阶段 9000 页终版里该语言的 900 页，减去被抽作合成评测集的 90 页。“书籍正文来自真实 PDF”= 第二批书籍页里正文取自 FinePDFs 真实 PDF 的比例（其余取自维基百科）。右侧是该语言现有的大模型内容包数量。</p></section>
<section><h2>内容多样性：这批数据最大的短板</h2>
<div class="grid g2"><div class="card"><h3>现状</h3><p>论文、试卷、PPT、研报、教材、杂志这 6 类的文字来自大模型写的“内容包”（一个包 = 一份完整文档的文字，可排出好几页）。现在每种语言每类只有 20~40 个包（荷兰文、波兰文 6~10 个），却要撑起每类 1,111 页——例如印地文论文包 {hi_paper} 个、论文页 2,222 页，每个包平均被反复使用约 {2222 / max(1, hi_paper):.0f} 次。版式、字体、成像每页都不同，但文字大量重复。</p></div>
<div class="card"><h3>影响与对策</h3><p>用来做试点训练（看多语种版式和文字体系有没有帮助）是够的；但正式训练要避免模型背下这几百份文字。正式生产 10 万页 / 语言需要每种语言约 3.5 万个新内容包，钱和时间主要花在这一步（见 <a href="production.html">批量生产</a> 页的成本模型）。书籍页不用内容包：正文来自维基百科和 FinePDFs 真实 PDF，正式生产时应把真实 PDF 正文的读入上限从每语种 600 篇调大。</p></div></div></section>
<section><h2>和评测集的关系（防止“考题泄漏”）</h2>
<div class="grid g3"><div class="card"><h3>合成评测集（旧 10 语）</h3><p>是从第一阶段 9000 页里抽的 900 页，训练时必须扣掉——上表已扣除。</p></div>
<div class="card"><h3>合成评测集（全部 22 语）</h3><p>和训练数据共用同一套模板和同一批内容包。用这批数据训练后，合成集上的分数会偏高，不能作为主要依据；以真实评测集为准。要得到干净的合成评测，需要留出一批只给评测用的内容包。</p></div>
<div class="card"><h3>真实评测集</h3><p>核查发现下表中的文档也在书籍正文池里（原计划的剔除规则当时没有实现，现已补上）。第二批里含有这些文档文字的 <b>{len(hits)}</b> 页，训练前删除（上表“需删”一列）。</p></div></div>
{ov_tbl}</section>
<section><h2>数据位置与格式</h2>
<div class="card"><ul>
<li>第二批（v7）：JFS <code>processed/synthdog_doc/prod200k/g1~g4/shards/*.parquet</code>，每组 5 种语言、2,084 个分片；每行一页，列为 <code>name / doc_type / lang / branch（成像方式）/ width / height / image（JPEG 字节）/ odb（OmniDocBench 标注 JSON）/ markdown（阅读顺序 Markdown）/ meta（生成参数 JSON）</code>。</li>
<li>第一批（v6）：JFS <code>processed/synthdog_doc/sdd-v6/pages/</code>，每页 4 个文件（.jpg / .json / .md / .meta.json）。</li>
<li>拿去训练：serve-train 的数据契约是“messages + 图片”。大数据量推荐其预物化 parquet（内嵌图片字节、全局打散、流式读取）路线；需要写一个转换脚本，把 markdown 作为回答、统一提示词作为提问，并与评测时的输出约定对齐。</li></ul></div></section>
<section><h2>模板样张（第二批，每种语言 × 每类版面各一页，点击看大图）</h2>
<p class="note">优先展示“数字原生”成像的页；同一格里的其余页面版式、字体、成像方式各不相同。</p>{grid_tbl}</section>
"""
    page(portal, "train.html", "训练数据", body, extra_css="table.t td img{width:104px;border:1px solid var(--line);border-radius:4px;background:#fff}")


def score_cell(model):
    if not model or model.get('overall') is None:
        return '<span class="note">待测</span>'
    mark = ' †' if model.get('healthy') is False else ''
    return fmt(model['overall'], 2) + mark


PILOT_DATASETS = ('official1651', 'synthetic1980', 'real1883')
SCORE_DATASETS = {'official1651': ('原始 OmniDocBench', 1651), 'synthetic1980': ('多语言合成', 1980),
                  'real1883': ('多语言真实', 1883)}
PILOT_STAGES = {'one_stage': '一阶段 · 整页直出', 'two_stage': '两阶段 · 预测布局后识别'}
PILOT_ARM_LETTERS = {'A_real_synth': 'A', 'B_synth': 'B', 'C_synth_elements': 'C'}
COMPARISON_FIELDS = ('dataset_sha256', 'gt_sha256', 'ruler_id', 'setting_id', 'stage')
PILOT_ARM_PAIRS = (('B_synth', 'C_synth_elements'), ('B_synth', 'A_real_synth'),
                   ('C_synth_elements', 'A_real_synth'))


def pilot_delta(result, reference):
    """Do not subtract results whose dataset, inference or scorer is unknown."""
    if not result or not reference:
        return None
    if any(value.get('status') != 'verified' for value in (result, reference)):
        return None
    for key in COMPARISON_FIELDS:
        if not isinstance(result.get(key), str) or not result[key] or result[key] != reference.get(key):
            return None
    if not result.get('pages') or result['pages'] != reference.get('pages'):
        return None
    scores = (result.get('overall'), reference.get('overall'))
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in scores):
        return None
    return scores[0] - scores[1]


def export_score(rows, cohort, model, recipe, inference, dataset, record, components=None):
    """Append the measured value, including zero; never export an unverified trial score."""
    name, pages = SCORE_DATASETS[dataset]
    value = record.get('overall') if record else None
    flag = ''
    if value is not None:
        if (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100
                or type(record.get('pages')) is not int or record['pages'] != pages):
            raise ValueError(f'invalid published score or page count: {model}/{dataset}')
        health = record.get('healthy')
        flag = ('否' if health is True else '是' if health is False else '未记录')
    elif record and record.get('status') in ('verified', 'score_verified'):
        raise ValueError(f'published score missing: {model}/{dataset}')
    row = (cohort, model, recipe, inference, name, pages, '已测' if value is not None else '待测', value, flag)
    rows.append(row)
    if components is not None:
        components.append((row, record))


def score_download(rows):
    """Embed the CSV in the HTML so a saved page and its export always share one snapshot."""
    buf = io.StringIO(newline='')
    writer = csv.writer(buf)
    writer.writerow(('对照口径', '模型', '训练配方', '预测方式', '评测集', '评测集总页数', '状态',
                     '综合分（0–100）', '评分回退或降级'))
    for row in rows:
        # Spreadsheet applications may interpret leading operators in a display name.
        writer.writerow("'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@'))
                        else v for v in row)
    data = base64.b64encode(buf.getvalue().encode('utf-8-sig')).decode('ascii')
    return ('<p id="score-download"><a download="synthdog-doc-scores.csv" '
            f'href="data:text/csv;charset=utf-8;base64,{data}">下载三套评测的综合分（CSV）</a>'
            ' · 含参考榜、试点原模型和 A/B/C。待测分数留空，实测零分保留；'
            '评分回退或降级单列。CSV 保留原始精度，网页显示两位小数。</p>')


def pilot_comparison_table(pilot, export_rows=None, components=None):
    """Keep the two inference chains and their original-model baselines separate."""
    baselines = pilot.get('baselines', {})
    rows = []

    def cells(results, reference, stage, recipe):
        values = []
        for dataset in PILOT_DATASETS:
            result = results.get(dataset)
            # A raw score in an unfinished scoring batch is not a published result.
            if export_rows is not None:
                export_score(export_rows, '试点 · 中文指令 16K', 'Qwen3.5-4B', recipe,
                             PILOT_STAGES[stage], dataset,
                             result if result and result.get('status') == 'verified' else None, components)
            if not result or result.get('status') != 'verified':
                values.append('<span class="note">待测</span>')
                continue
            if result.get('stage') != stage:
                raise ValueError('pilot result assigned to the wrong inference stage')
            cell = score_cell(result)
            delta = pilot_delta(result, reference.get(dataset))
            if delta is not None:
                cell += f' <span class="note">({delta:+.2f})</span>'
            values.append(cell)
        return values

    for stage, label in PILOT_STAGES.items():
        baseline = baselines.get(stage, {})
        rows.append(['<b>原始 Qwen3.5-4B</b><br><span class="note">微调对照 · 16K 输出上限</span>',
                     label, e(baseline.get('status', '同配置基线待测')),
                     *cells(baseline.get('results', {}), {}, stage, '原模型（未微调）')])
    for run in pilot.get('runs', []):
        letter = PILOT_ARM_LETTERS.get(run.get('arm'))
        recipe = f'{letter} 组 · {run["label"]}' if letter else run['label']
        for stage, label in PILOT_STAGES.items():
            experiment = run.get('stages', {}).get(stage, {})
            rows.append([f'<b>{e(recipe)}</b>', label,
                         e(experiment.get('status', run.get('status', '待开训'))),
                         *cells(experiment.get('results', {}),
                                baselines.get(stage, {}).get('results', {}), stage, recipe)])
    return table(['实验 / 训练配方', '预测方式', '当前状态', '官方 OmniDocBench ↑',
                  '多语言合成 ↑', '多语言真实 ↑'], rows, num_cols=(3, 4, 5))


def pilot_stage_comparison_table(pilot):
    """Keep registered runs visible while waiting for their verified stage differences."""
    if not any(pilot.get(key) for key in ('baselines', 'runs', 'stage_comparisons')):
        return ''
    rows = []
    sources = {'original-v2': pilot.get('baselines', {})}
    # These names identify the frozen recipes. Free-form run or comparison labels
    # can collide and must never decide which checkpoint a displayed row denotes.
    labels = {'original-v2': '原始 Qwen3.5-4B', 'A_real_synth': 'A 组 · 真实五任务 + 合成整页',
              'B_synth': 'B 组 · 仅合成整页', 'C_synth_elements': 'C 组 · 合成整页 + 布局 + 裁块'}
    for run in pilot.get('runs', []):
        if 'arm' not in run:
            continue
        arm = run['arm']
        if arm not in labels or arm in sources:
            raise ValueError('unknown or duplicate stage comparison subject')
        sources[arm] = run.get('stages', {})
    comparisons = {}
    for item in pilot.get('stage_comparisons', []):
        model = item['model']
        if model not in sources or model in comparisons:
            raise ValueError('unknown or duplicate stage comparison')
        comparisons[model] = item.get('results', {})
    for model, stages in sources.items():
        cells = []
        for dataset in PILOT_DATASETS:
            paired = comparisons.get(model, {}).get(dataset)
            if not paired or paired.get('status') != 'comparison_verified':
                cells.append('<span class="note">待比较</span>')
                continue
            one = stages.get('one_stage', {}).get('results', {}).get(dataset, {})
            two = stages.get('two_stage', {}).get('results', {}).get(dataset, {})
            delta = paired.get('overall_delta')
            receipt = paired.get('receipt_sha256')
            same_fields = ('checkpoint_sha256', 'dataset_sha256', 'gt_sha256', 'ruler_id')
            if (any(s.get('status') != 'verified' for s in (one, two)) or
                    (one.get('stage'), two.get('stage')) != ('one_stage', 'two_stage') or
                    not isinstance(receipt, str) or not receipt or
                    any(s.get('receipt_sha256') != receipt for s in (one, two)) or
                    any(not isinstance(one.get(k), str) or not one[k] or one[k] != two.get(k) for k in same_fields) or
                    any(type(s.get('pages')) is not int or s['pages'] <= 0 for s in (one, two)) or
                    one['pages'] != two['pages'] or
                    any(type(s.get('overall')) not in (int, float) or not 0 <= s['overall'] <= 100 for s in (one, two)) or
                    type(delta) not in (int, float) or not math.isfinite(delta) or
                    not math.isclose(two['overall'] - one['overall'], delta, rel_tol=0, abs_tol=1e-9)):
                raise ValueError('paired stage change does not match the published scores')
            cell = f'{delta:+.2f}'
            if one.get('healthy') is False or two.get('healthy') is False:
                cell += ' †'
            if 'ci95' not in paired:
                raise ValueError('missing paired interval evidence')
            interval = paired['ci95']
            if interval is not None:
                if (not isinstance(interval, (list, tuple)) or len(interval) != 2
                        or not all(type(v) in (int, float) and -100 <= v <= 100 for v in interval) or
                        interval[0] > interval[1]):
                    raise ValueError('invalid paired interval')
                cell += f'<br><span class="note">[{interval[0]:+.2f}, {interval[1]:+.2f}]</span>'
            else:
                cell += '<br><span class="note">配对区间不可用</span>'
            normal_pages = paired.get('normal_pages')
            normal_delta = paired.get('normal_delta')
            if normal_pages is None and normal_delta is not None:
                raise ValueError('invalid normal-page population')
            if normal_pages is not None:
                if type(normal_pages) is not int or not 0 <= normal_pages <= one['pages']:
                    raise ValueError('invalid normal-page population')
                if normal_delta is not None and (
                        type(normal_delta) not in (int, float) or not math.isfinite(normal_delta) or
                        not -100 <= normal_delta <= 100 or normal_pages == 0):
                    raise ValueError('invalid normal-page score change')
                normal_score = f'{normal_delta:+.2f}' if normal_delta is not None else '分项不足，未计算'
                cell += (f'<br><span class="note">共同正常非空 {normal_pages:,} 页：'
                         f'{normal_score}</span>')
            cells.append(cell)
        rows.append([e(labels[model]), *cells])
    return ('<h3>同一模型：二阶段相对一阶段的变化</h3>' +
            table(['模型 / 训练配方', '官方 OmniDocBench', '多语言合成', '多语言真实'],
                  rows, num_cols=(1, 2, 3)) +
            '<p class="note">分差 = 二阶段 − 一阶段，正值表示二阶段分数更高。'
            '方括号为 95% 配对重抽样区间；它只衡量这批评测样本的波动，'
            '不包含训练随机种子或重复推理的波动。真实文档按 PDF 成组抽样；'
            '合成集按页抽样，区间未覆盖共享模板和内容池造成的相关性。'
            '“共同正常非空”只统计两种预测均正常结束且非空的页面，另算该子集内分差；'
            '它用于观察截断、空输出以外的差异，不是全量差距的因果解释。'
            '正常结束不代表识别正确；子集缺少公式或表格等分项时不填综合分。'
            '† 表示参与比较的评分有匹配回退或降级，完整页数仍保留；通过数值核验不等于没有评分回退。</p>'
            '<p class="note"><a href="https://github.com/wangbinDL/SynthDoG_Doc/blob/'
            'e6b9d025da7b6b19efa88cb88cd0e2f59a0fe4cb/synthdog_doc/docs/pilot_stage_work_20261204.md">'
            '原模型、B、C 在两种预测方式下分别生成多少 token？查看逐项得分、整页数和裁块数。</a></p>')


def pilot_real_language_table():
    """Show all four weights on the same language partitions of both multilingual sets."""
    path = Path(__file__).resolve().parents[1] / 'docs/pilot_multilingual_groups_20261206.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != '4d5d98f3d623c7ec6df40622b615babd035e9c28dd5483ed957586e56838db34':
        raise ValueError('multilingual results differ from the verified report')
    verified = json.loads(raw)
    panels = []
    for dataset, title, n_nl, n_pl, n_other, n_all in (
            ('real', '真实', 89, 88, 1706, 1883), ('synthetic', '合成', 90, 90, 1800, 1980)):
        scores = verified[dataset]['results']
        n_pair = n_nl + n_pl
        rows = []
        for arm, label in [('original-v2', '未微调'), ('arm-a-v2', 'A · 真实五任务、合成整页'),
                           ('arm-b-v2', 'B · 仅合成整页'), ('arm-c-v2', 'C · 合成整页、布局和裁块')]:
            for stage, how in [('one_stage', '整页直出'), ('two_stage', '预测布局后逐块识别')]:
                values = scores[arm][stage]
                rows.append([label, how, *(fmt(values[k]['overall']) for k in ('in_common_recipe', 'nl_pl', 'full'))])
        support = scores['original-v2']['one_stage']['nl_pl']['metric_pages']
        caveat = ('只有 6 个公式有分页，少数页面即可明显改变分组综合分。真实标签来自模型共识。'
                  if dataset == 'real' else '训练与合成评测共用部分模板与内容，不能把这组得分解释为真实文档效果。')
        panels.append(
            f'<details id="pilot-{dataset}-language"><summary>多语言{title}集：这批合成训练页未包含的荷兰语和波兰语，效果如何？</summary>'
            f'<p>两种语言合计 {n_pair} 页（荷兰语 {n_nl} 页、波兰语 {n_pl} 页）。只按本轮新增的合成整页分组，'
            '无法判断原模型或真实五任务训练数据是否见过这些语言。下表列出底座与三种配方。</p>'
            + table(['模型', '预测方式', f'合成训练页覆盖的 20 种语言（{n_other:,} 页）',
                     f'荷兰语＋波兰语（{n_pair} 页）', f'{title}全集（{n_all:,} 页）'], rows, num_cols=(2, 3, 4))
            + f'<p class="note">{n_pair} 页中，有文字、公式、表格评分的分别为 {support["text_edit"]}、'
            f'{support["formula_cdm"]}、{support["table_teds"]} 页。每项先按自己的有效页取平均，三项再等权。'
            + caveat + '分组保留原评分中的备用匹配页。B 的两阶段 0.00 是实际拼页为空。'
            '这些分组未计算置信区间；两种语言合计不能代替逐语种结论。</p></details>')
    return ''.join(panels)


def pilot_cross_arm_table(pilot):
    """Keep all eighteen recipe comparisons visible, including missing results."""
    runs = {run['arm']: run for run in pilot.get('runs', []) if 'arm' in run}
    labels = {'A_real_synth': 'A 真实五任务 + 合成整页', 'B_synth': 'B 仅合成整页',
              'C_synth_elements': 'C 合成整页 + 元素 + 布局'}
    comparisons = {}
    for row in pilot.get('cross_arm_comparisons', []):
        key = (row['reference'], row['candidate'], row['stage'])
        if key[:2] not in PILOT_ARM_PAIRS or key[2] not in PILOT_STAGES or key in comparisons:
            raise ValueError('unknown or duplicate cross-arm comparison')
        comparisons[key] = row.get('results', {})
    rows = []
    for reference, candidate in PILOT_ARM_PAIRS:
        for stage, stage_label in PILOT_STAGES.items():
            cells = []
            for dataset in PILOT_DATASETS:
                paired = comparisons.get((reference, candidate, stage), {}).get(dataset)
                if not paired or paired.get('status') != 'comparison_verified':
                    cells.append('<span class="note">待比较</span>')
                    continue
                scores = [runs.get(arm, {}).get('stages', {}).get(stage, {}).get('results', {}).get(dataset, {})
                          for arm in (reference, candidate)]
                delta = pilot_delta(scores[1], scores[0])
                if (delta is None or any(not paired.get(role + '_receipt_sha256') or
                                        paired[role + '_receipt_sha256'] != score.get('receipt_sha256')
                                        for role, score in zip(('reference', 'candidate'), scores, strict=True)) or
                        type(paired.get('overall_delta')) not in (int, float) or
                        not math.isfinite(paired['overall_delta']) or
                        not math.isclose(delta, paired['overall_delta'], rel_tol=0, abs_tol=1e-9)):
                    raise ValueError('cross-arm comparison does not match published scores')
                cell = f'{delta:+.2f}' + (' †' if any(s.get('healthy') is False for s in scores) else '')
                interval = paired.get('ci95')
                if interval is None:
                    cell += '<br><span class="note">配对区间不可用</span>'
                else:
                    if (len(interval) != 2 or any(type(v) not in (int, float) or not math.isfinite(v)
                                                  for v in interval) or interval[0] > interval[1]):
                        raise ValueError('invalid cross-arm interval')
                    cell += f'<br><span class="note">[{interval[0]:+.2f}, {interval[1]:+.2f}]</span>'
                pages, normal_delta = paired.get('normal_pages'), paired.get('normal_delta')
                if type(pages) is not int or not 0 <= pages <= scores[0]['pages']:
                    raise ValueError('invalid cross-arm normal population')
                if normal_delta is not None and (type(normal_delta) not in (int, float) or
                                                 not math.isfinite(normal_delta) or
                                                 not -100 <= normal_delta <= 100 or pages == 0):
                    raise ValueError('invalid cross-arm normal delta')
                normal_text = f'{normal_delta:+.2f}' if normal_delta is not None else '分项不足，未计算'
                cell += f'<br><span class="note">共同正常非空 {pages:,} 页：{normal_text}</span>'
                cells.append(cell)
            rows.append([e(labels[candidate] + ' − ' + labels[reference]), stage_label, *cells])
    return ('<h3 id="pilot-cross-arm">三组训练配方：直接对照</h3>' +
            table(['配方分差（前者 − 后者）', '预测方式', '官方 OmniDocBench', '多语言合成', '多语言真实'],
                  rows, num_cols=(2, 3, 4)) +
            '<p class="note">固定展示全部 18 项比较；两组最终存点、完整评分和比较任务均核验完成后才填值。'
            '正值表示前者更高。各配方训练数据量、步数与计算量不同，不能把差异解释为等算力下某类数据的单独作用。'
            '方括号为每项比较各自的 95% 配对区间，仅含评测抽样波动；未做多重比较校正，不能据此宣称最终赢家的置信度。'
            '官方集按文档文件名分组（未识别的按单页）；真实集按源 PDF；合成集按页，未覆盖共享模板和内容池的相关性。'
            '“共同正常非空”为双方均正常结束且非空的子集分差，使用子集自己的分母，不等同于全量贡献或因果收益。'
            '† 表示评分存在回退或降级，完整页数仍保留；正常结束不代表识别正确。</p>')


def cleaned_empty_cell(result):
    """A missing counter is different from a measured zero or a direct Markdown input."""
    value = result.get('empty_after_clean')
    if result.get('markdown_collection') == 'direct_markdown':
        return '不适用' if value is None else '待核对'
    if value is None:
        return '未记录'
    outputs = result['prediction_status']
    if type(value) is not int or not 0 <= value <= outputs.get('ok', 0) + outputs.get('truncated', 0):
        return '待核对'
    return value


def three_dataset_table(synth, real):
    official_path = D / 'bench/runs/official1651/report.json'
    official = json.loads(official_path.read_text()) if official_path.exists() else {'models': {}}
    rows = []
    export_rows = []
    components = []
    for name, model in synth.items():
        if name == 'gt-oracle':
            continue
        pipeline = '版面检测 → 逐块识别' if name in ('MinerU2.5-Pro', 'PaddleOCR-VL-1.6') else '整页 → Markdown'
        method = e(pipeline)
        if name == 'Qwen3.5-4B':
            method += ('<br><span class="note">参考配置 · 8K 输出上限；'
                       '<a href="#pilot-compare">微调对照用 16K</a></span>')
        for dataset, report in zip(PILOT_DATASETS, (official['models'], synth, real or {}), strict=True):
            cohort = '参考榜 · 英文整页 8K' if name == 'Qwen3.5-4B' else '参考榜 · 各模型既有配置'
            export_score(export_rows, cohort, model['display'], '参考模型', pipeline, dataset, report.get(name), components)
        rows.append([f"<b>{e(model['display'])}</b>", method, score_cell(official['models'].get(name)),
                     score_cell(model), score_cell((real or {}).get(name))])
    out = table(['模型', '推理流程', '官方 OmniDocBench · 1651 页 ↑', '多语言合成 · 1980 页 ↑',
                 '多语言真实 · 1883 页 ↑'], rows, num_cols=(2, 3, 4))
    out += ('<p><a href="pilot-progress/model-comparison.html"><b>打开模型对比与同页实例 →</b></a> '
            '切换三套评测集，比较八个参考模型、Qwen 原模型及 A/B/C 的真实输出，'
            '在同一张图上查看标注或各配方实际送去识别的框。</p>')
    final_report_available = (D / 'portal/pilot-progress/final-comparison.html').is_file()
    if final_report_available:
        out += ('<p id="pilot-final-report"><a href="pilot-progress/final-comparison.html">'
                '三组最终成绩单：48 项实测分、18 项配方差值与使用建议（可打印） →</a></p>')
    out += ('<p class="note">三列分别在各自完整评测集上打分，均为 0–100 综合分。'
            '“官方”指 OmniDocBench 原始评测集；本表填入本项目实测值。待测不代表 0 分。'
            '† 表示评分过程中存在回退或降级，需结合逐页记录解释；目前合成 Qwen3.5-4B 有 2 页匹配超时回退，'
            '真实 PaddleOCR-VL-1.6 有 1 页；Step-5 Preview 合成、真实各 1 页（新 12 语子集也有 1 页，旧 10 语子集没有）。'
            '合成集与训练共享模板和内容包，只作域内诊断。</p>')
    if official.get('provenance'):
        p = official['provenance']
        out += f'<p class="note">官方集实测来源：{e(p.get("run"))}；标注 SHA-256：<code>{e(p.get("gt_sha256"))}</code></p>'
        if p.get('note'):
            out += f'<p class="note">{e(p["note"])}</p>'
        details = []
        for name, result in official['models'].items():
            counts = result.get('prediction_status')
            if counts is None:
                continue
            failures = sum(value for key, value in counts.items()
                           if key not in ('ok', 'truncated'))
            fallback = sum(result.get('match_fallbacks', {}).values())
            details.append([e(result.get('display', name)), result['pages'],
                            counts.get('ok', 0), counts.get('truncated', 0), failures,
                            cleaned_empty_cell(result), fallback])
        if details:
            out += ('<details><summary>官方集：完整页数、输出截断与评分回退</summary>' +
                    table(['模型', '评测页数', '正常输出', '截断输出', '失败 / 空输出',
                           '清理后变为空白', '评分回退'],
                          details, num_cols=(1, 2, 3, 4, 5, 6)) +
                    '<p class="note">截断页保留已生成内容，失败和空输出页也计入完整评测。'
                    '正常输出仅表示推理正常结束，不表示内容全部识别正确。'
                    '“清理后变为空白”统计正常或截断的返回经 Markdown 清理后为空的页，已包含在前述页数中。'
                    '直接提交 Markdown 的模型不适用；未记录表示没有取得该计数。</p></details>')
    pilot_path = D / 'portal_src/pilot_qwen35.json'
    pilot = json.loads(pilot_path.read_text()) if pilot_path.exists() else {'runs': []}
    out += ('<h3 id="pilot-compare">Qwen3.5-4B：三组训练 × 两种预测方式</h3>'
            '<p>看微调变化，请比较下表中同一种预测方式的原模型和 A、B、C。'
            '本表统一使用五任务中文指令、16K 输出上限和 64K 上下文；'
            '上面的参考榜单使用英语整页指令、8K 输出上限和 16K 上下文评测 Qwen3.5-4B。</p>')
    out += pilot_comparison_table(pilot, export_rows, components)
    out += score_download(export_rows)
    out += score_component_panel(components, SCORE_DATASETS, PILOT_STAGES['one_stage'], pilot_delta, table)
    out += pilot_recipe_table(D / 'pilot-20261128', table)
    if final_report_available and len(export_rows) == 48 and all(row[6] == '已测' for row in export_rows):
        out += ('<p class="note">三组训练和三套评测均已完成。'
                '<a href="pilot-progress/training-inputs.html">查看最终训练用量</a> · '
                '<a href="pilot-progress/latest.html">结项记录与历史小时报告</a></p>')
    elif pilot.get('progress_snapshot'):
        progress = pilot['progress_snapshot']
        freshness = '状态观测已过期，等待刷新' if progress.get('stale') else '运行状态核验时间'
        out += f'<p class="note">{e(freshness)}：{e(display_time(progress["observed_at"]))}。步数到顶后仍须通过存点与数据消费验收。</p>'
    if (D / 'portal/pilot-progress/latest.html').is_file():
        out += ('<p><a href="pilot-progress/latest.html">查看小时进度快照：已完成 / 进行中 / 剩余</a>'
                ' · <a href="pilot-progress/latest.md">下载文字版</a></p>')
    out += f'<p class="note">{e(pilot.get("note", "微调结果只在训练完成、checkpoint 核验和同配置评测通过后填入。"))}</p>'
    out += ('<p class="note">括号内为相对同种预测方式原始模型的分差。只有数据版本、标注、评分器、'
            '生成设置和页数全部一致且完成核验时才显示分差；尚未完成的项显示“待测”。'
            '两阶段使用模型预测框，不使用标注框。单训练种子的试点不代表多种子稳定性。</p>')
    out += baseline_effects_table(pilot, D / 'pilot-20261128/eval', table, pilot_delta, PILOT_STAGES)
    out += pilot_stage_comparison_table(pilot)
    out += pilot_cross_arm_table(pilot)
    out += pilot_real_language_table()
    out += crop_recall_table(Path(__file__).resolve().parents[1] / 'docs', table)
    reference_path = D / 'portal_src/official_odb_reference.json'
    if reference_path.exists():
        refs = json.loads(reference_path.read_text())
        rrows = [[e(m['_model']), fmt(m['overall'], 2)] for name, m in refs.items() if not name.startswith('_')]
        out += ('<details><summary>查看官方公开榜单参考分（与本次实测分开）</summary>' +
                table(['官方发布模型 / 流程', '官方公开综合分 ↑'], rrows, num_cols=(1,)) +
                f'<p class="note">来源：<a href="https://github.com/opendatalab/OmniDocBench">OmniDocBench README</a>；'
                f'记录日期 {e(refs.get("_retrieved"))}，v1.6_full / 1651 页。Paddle 官方流程与这里的 XY-cut 复现不同，'
                '这些参考分不参与本次微调增益计算。</p></details>')
    return out


def build_benchmark(portal):
    rep = json.loads((D / "bench/runs/bench1980/report.json").read_text())
    sub = {k: json.loads((D / f"bench/runs/{k}/report.json").read_text())["models"] for k in ("bench900", "bench1080")}
    realp = D / "bench/runs/real1591/report.json"
    real = json.loads(realp.read_text())["models"] if realp.exists() else None
    M = rep["models"]
    names = [n for n in M if n != "gt-oracle"] + (["gt-oracle"] if "gt-oracle" in M else [])
    best = max(M[n]["overall"] for n in names if n != "gt-oracle")
    best_name = next(M[n]["display"] for n in names if M[n]["overall"] == best)
    rows = []
    for n in names:
        m = M[n]
        ned = (((m.get("text_metric") or {}).get("all") or {}).get("all") or {}).get("ned_strict")
        fa = (m.get("run") or {}).get("first_attempt") or {}
        st = (m.get("run") or {}).get("status") or {}
        fails = sum(v for k, v in fa.items() if k != "ok")
        final_fail = sum(v for k, v in st.items() if k not in ("ok", "missing"))
        ov = f'<span class="{"best" if m["overall"] == best else ""}">{m["overall"]:.2f}</span>'
        rows.append([f"<b>{e(m['display'])}</b>", ov, fmt(sub["bench900"].get(n, {}).get("overall"), 2),
                     fmt(sub["bench1080"].get(n, {}).get("overall"), 2), fmt(m["text_edit"], 3),
                     fmt(m["formula_cdm"], 1, True), fmt(m["table_teds"], 1, True), fmt(m["reading_order_edit"], 3),
                     fmt(ned, 3), "—" if n == "gt-oracle" else f"{fails} / {final_fail}"])
    main_tbl = table(["模型", "综合分 ↑（22 语，1980 页）", "旧 10 语（900 页）", "新 12 语（1080 页）", "文本编辑距离 ↓",
                      "公式 CDM ↑", "表格 TEDS ↑", "阅读顺序 ↓", "页级字符错误率 ↓（保留附标）", "失败页：首次 / 重试后"],
                     rows, num_cols=(1, 2, 3, 4, 5, 6, 7, 8, 9))

    def bucket_table(Ms, prefix, labels, metric="overall", order=None):
        keys = sorted({k.split(": ", 1)[1] for n in names for k in Ms[n]["buckets"] if k.startswith(prefix + ": ")},
                      key=lambda k: (order.index(k) if order and k in order else 99, k))
        out = []
        for n in names:
            if n not in Ms:
                continue
            bs = Ms[n]["buckets"]
            if metric == "text":
                vals = [(lambda b: (1 - b["text_edit"]) * 100 if b and b.get("text_edit") is not None else None)(
                    bs.get(f"{prefix}: {k}")) for k in keys]
            else:
                vals = [partial_overall(bs.get(f"{prefix}: {k}")) for k in keys]
            cells = []
            for v in vals:
                if v is None:
                    cells.append("—")
                    continue
                x, star = v if isinstance(v, tuple) else (v, "")
                cells.append(f'<span class="{"weak" if x < 80 else ""}">{x:.1f}{star}</span>')
            out.append([f"<b>{e(Ms[n]['display'])}</b>"] + cells)
        return table(["模型"] + [e(labels.get(k, k)) for k in keys], out, num_cols=tuple(range(1, len(keys) + 1)))
    LJ = json.loads((D / "portal_src/languages.json").read_text())["languages"]
    L = {r["code"]: r["zh"] for r in LJ}
    lorder = [r["code"] for r in sorted(LJ, key=lambda r: r["rank"] or 99)]
    lang_tbl = bucket_table(M, "sdd_lang", L, order=lorder)
    type_tbl = bucket_table(M, "sdd_doc_type", TYPE_ZH, metric="text", order=list(TYPE_ZH))
    br_tbl = bucket_table(M, "sdd_branch", {"digital": "数字原生", "scan": "扫描复印", "photo": "手机翻拍"},
                          order=["digital", "scan", "photo"])
    if real:
        rrows = []
        rbest = max(m["overall"] for n, m in real.items() if n != "gt-oracle" and m.get("overall") is not None)
        for n in names:
            if n not in real:
                continue
            m = real[n]
            ned = (((m.get("text_metric") or {}).get("all") or {}).get("all") or {}).get("ned_strict")
            ov = f'<span class="{"best" if m["overall"] == rbest else ""}">{fmt(m["overall"], 2)}</span>'
            loo = fmt(m.get("overall_loo"), 2) if m.get("overall_loo") is not None else "—"
            rrows.append([f"<b>{e(m['display'])}</b>", ov, loo, fmt(m["text_edit"], 3), fmt(m["formula_cdm"], 1, True),
                          fmt(m["table_teds"], 1, True), fmt(m["reading_order_edit"], 3), fmt(ned, 3)])
        rc = rank_corr({n: M[n]["overall"] for n in names if n != "gt-oracle"},
                       {n: real[n]["overall"] for n in real if n != "gt-oracle"})
        real_html = table(["模型", "综合分 ↑", "留一法综合分（去掉自己那一票）", "文本编辑距离 ↓", "公式 CDM ↑", "表格 TEDS ↑",
                           "阅读顺序 ↓", "页级字符错误率 ↓"], rrows, num_cols=(1, 2, 3, 4, 5, 6, 7))
        if rc:
            real_html += (f"<p>合成集（22 语）与真实集的模型排名一致性：Spearman ρ = <b>{rc['spearman']:.2f}</b>，"
                          f"Kendall τ = <b>{rc['kendall']:.2f}</b>（{rc['n']} 个模型）。</p>")
        top = sorted((m for n, m in real.items() if n != "gt-oracle"), key=lambda m: -m["overall"])
        bias = []
        for subj, var in (("gpt-6-astra", "noastra"), ("claude-opus-5-5-pretrain", "noopus")):
            if subj in real and "gpt-6.1-sol" in real and real[subj].get("variants") and real["gpt-6.1-sol"].get("variants"):
                ds = real[subj]["variants"][var]["overall"] - real[subj]["overall"]
                db = real["gpt-6.1-sol"]["variants"][var]["overall"] - real["gpt-6.1-sol"]["overall"]
                bias.append(f"{e(real[subj]['display'])} 去掉自己那一票后掉 {-ds:.2f} 分，同一真值下 GPT-6.1-Sol 掉 {-db:.2f} 分（自评偏差约 {db - ds:+.2f}）")
        real_html += f"""<div class="card" style="margin-top:12px"><h3>怎么读</h3><ul>
<li>前三名（{e(top[0]['display'])} {top[0]['overall']:.2f}、{e(top[1]['display'])} {top[1]['overall']:.2f}、{e(top[2]['display'])} {top[2]['overall']:.2f}）相差不到 {top[0]['overall'] - top[2]['overall']:.1f} 分；换成留一法真值后顺序会变，应视为并列第一梯队。</li>
<li>合成集能分出“通用大模型 vs 专用小模型”两个梯队，但梯队内部顺序与真实集不同：真实文档的表格、公式和扫描件更多，Qwen3.8-27B 的公式分（CDM）明显掉队，MinerU2.5-Pro 与 PaddleOCR-VL-1.6 反超它；合成集的排名一致性 ρ 因此只有中等水平。</li>
<li>自评偏差很小：{"；".join(bias)}。三个 API 大模型在两种“两人真值”下都掉 1~2 分、MinerU 与 PaddleOCR-VL 反而涨分，去掉哪位标注者都一样——推断是两人真值在分歧处取 Gemini 的版本所致，而不是某位标注者偏袒自己。</li></ul></div>"""
        real_html += ("<h3 style='margin-top:14px'>真实集分语言</h3>" + bucket_table(real, "sdd_lang", L, order=lorder) +
                      "<p class='note'>带 * 的格：该语种的真实页里没有独立公式（或没有表格），三项综合分算不出来，取可用项的平均。</p>" +
                      "<h3 style='margin-top:14px'>真实集分文档类型（文本得分）</h3>" +
                      bucket_table(real, "sdd_doc_type", TYPE_ZH, metric="text", order=list(TYPE_ZH)))
    else:
        real_html = "<p class='note'>真实评测集的标注完成后在此打分（7 个模型 + 标注自检 + 留一法）。</p>"
    comparison = three_dataset_table(M, real)
    n_models = len([n for n in M if n != 'gt-oracle'])
    body = f"""
<section><h1>模型评测</h1>
<p class="sub">比较 {n_models} 个文档解析模型在官方 OmniDocBench、多语言合成、多语言真实三套评测集上的表现，并跟踪 Qwen3.5-4B 微调前后的变化。</p>
<div class="kpis"><div class="kpi"><b>1980</b>合成评测页（22 语 × 9 类，按成像分支分层）</div><div class="kpi"><b>{n_models}</b>个模型</div>
<div class="kpi"><b>{M['gt-oracle']['overall']:.2f}</b>标注自检分（拿标注当答案打分，验证流程）</div><div class="kpi"><b>{best:.2f}</b>最佳综合分（{e(best_name)}）</div></div></section>
<section><h2>三套评测集总览</h2>{comparison}</section>
<section><h2>总表（合成集）</h2>{main_tbl}
<p class="note">综合分 = ((1 − 文本编辑距离) × 100 + 公式 CDM × 100 + 表格 TEDS × 100) / 3（评分镜像 omnidocbench-eval:v16-flat1），阅读顺序单列。合成集由两批组成：旧 10 语 900 页（模板 v6）与新 12 语 1080 页（模板 v7），合在一起统一打分。“页级字符错误率”是补充指标：官方文本归一化会删掉组合附标（天城文元音符号、阿拉伯文标音符号等），这里保留它们、按整页阅读顺序计算。失败或缺失页以空输出保留在评测分母中；截断页保留已生成的正文，不统一改为空输出。</p></section>
<section><h2>分语言消融（合成集，综合分）</h2>{lang_tbl}
<p class="note">红色 = 低于 80。MinerU2.5-Pro 与 PaddleOCR-VL-1.6 在阿拉伯文、乌尔都文（Nastaliq）、波斯文上掉到 56~73；Qwen3.8-27B 与三个 API 大模型在这三种语言上保持 87~96，Qwen3.5-4B 为 75~79。Claude Opus 5.5 的英文分被 9 页英文报纸拖低：这些页两次请求都被网关拦截（输出内容过滤 / 流中断），按规则计为空输出。</p></section>
<section><h2>分文档类型（文本得分）</h2>{type_tbl}
<p class="note">文本得分 = (1 − 文本编辑距离) × 100。书籍、报纸等版面多数页没有公式或表格，算不出三项合成的综合分，所以按类型只比文本。</p></section>
<section><h2>分成像方式（综合分）</h2>{br_tbl}</section>
<section><h2>真实评测集</h2>{real_html}
<p class="note">真实集的构建方法、覆盖矩阵、许可分层见 <a href="evalset.html">真实评测集</a> 页。GPT-6-Astra 与 Claude Opus 5.5 同时是标注者之一，表中“留一法”一列是去掉该模型的标注、只用另外两位标注者重建真值后的得分，用来衡量“自己给自己出题”的偏差。</p></section>
<section><h2>评测设置</h2>
<div class="grid g2"><div class="card"><h3>模型与推理</h3><ul>
<li>MinerU2.5-Pro（1.2B）：官方两阶段（版面 → 逐块识别），vLLM 服务，1×H100。</li>
<li>PaddleOCR-VL-1.6（0.9B）：PP-DocLayoutV3 版面 + 逐区域识别的两阶段复现（阅读顺序用 XY-cut，不是官方排序模型，偏保守）。</li>
<li>Qwen3.5-4B：不开 thinking、repetition penalty 1.1、4MP；Qwen3.8-27B：开 thinking、不加 penalty、4MP。</li>
<li>{' / '.join(e(M[n]['display']) for n in names if n not in ('MinerU2.5-Pro', 'PaddleOCR-VL-1.6', 'Qwen3.5-4B', 'Qwen3.8-27B', 'gt-oracle'))}：同一套多语种整页 Markdown 提示词（要求原文照录、不翻译、保留本地数字，RTL 先右栏），effort = medium、输出上限 16000 token。</li></ul></div>
<div class="card"><h3>口径要点</h3><ul>
<li>页眉、页脚、页码按 OmniDocBench 规则不计分；图注照常转写。</li>
<li>修正了合成标注中关系字段名（relation → relation_type）与官方不一致的问题，否则评分器报错。</li>
<li>本轮新增评测只重试基础设施故障；拒答、内容过滤、截断和空输出作为模型结果保留，不重试。既有合成 / 真实基线曾采用历史重试策略，保留首次与最终状态，不能将其视为完全相同的请求策略。</li></ul></div></div></section>
"""
    page(portal, "benchmark.html", "模型评测", body)


def build_production(portal):
    P = json.loads((D / "portal_src/production.json").read_text()) if (D / "portal_src/production.json").exists() else {}
    bench = P.get("bench", [])
    rows = [[f"<b>{e(b['name'])}</b>", e(b.get("desc")), e(b["pages"]), f"{b['wall']:.0f}", f"{b['pages'] / b['wall']:.2f}",
             f"{b['cpu'] / b['pages']:.2f}", f"{b['cpu'] / b['wall']:.0f}"] for b in bench]
    btbl = table(["配置", "说明", "页数", "墙钟（秒）", "页 / 秒", "实耗 CPU 核·秒 / 页", "平均占用核数"], rows,
                 num_cols=(2, 3, 4, 5, 6)) if rows else "<p class='note'>压测进行中。</p>"
    bo = P.get("bakeoff", {})
    borows = [[f"<b>{e(r['name'])}</b>", e(r.get("all")), e(r.get("paper")), e(r.get("exam")), e(r.get("news")),
               e(r.get("cost_pack")), e(r.get("note", ""))] for r in bo.get("rows", [])]
    botbl = table(["候选模型", "不劣于 Sol（全部）", "论文", "试卷", "新闻编辑", "每包成本（USD，公开价量级）", "说明"], borows) \
        if borows else ""
    prod = P.get("run200k", {})
    if prod.get("groups"):
        Lz = {r["code"]: r["zh"] for r in json.loads((D / "portal_src/languages.json").read_text())["languages"]}
        grows = []
        for g in prod["groups"]:
            v = g.get("verify") or {}
            ok = (v.get("missing") == 0 and v.get("duplicates") == 0 and v.get("unexpected") == 0 and not g["verify_bad"])
            grows.append([f"<b>{e(g['group'])}</b>", e("、".join(Lz.get(c, c) for c in g["langs"].split(","))),
                          f"{g['pages']:,}", e(g["errors"]), f"{g['wall'] / 60:.1f}", f"{g['pages_per_sec']:.1f}",
                          f"{g['core_sec_per_page']:.2f}", f"{g['gb']:.0f}", e(g.get("shards")),
                          ("✅ " if ok else "⚠️ ") + f"缺 {e(v.get('missing'))} / 重 {e(v.get('duplicates'))} / 抽读坏 {g['verify_bad']}"])
        prod_tbl = table(["组", "语言（各 9 类 × 1111 页）", "页数", "失败", "墙钟（分钟）", "页 / 秒", "核·秒 / 页",
                          "产物 GB", "分片数", "验收（键差集 / 重复 / 抽样读回）"], grows, num_cols=(2, 3, 4, 5, 6, 7, 8))
        st = {}
        for g in prod["groups"]:
            for k, v in ((g.get("timing") or {}).get("stages") or {}).items():
                st.setdefault(k, []).append(v["median"])
        stage_zh = {"open": "开页面", "goto": "载入 HTML", "fonts": "等字体", "layout": "排版 JS", "extract": "取坐标",
                    "screenshot": "截图", "degrade_export": "图像退化 + 导出标注", "jpeg": "JPEG 编码", "write": "写出",
                    "build": "生成 HTML"}
        stage_html = "".join(f"<li>{e(stage_zh.get(k, k))}：<b>{sum(v) / len(v):.3f} 秒</b></li>" for k, v in st.items())
        em = {}
        for g in prod["groups"]:
            for k, v in ((g.get("verify") or {}).get("empty_markdown") or {}).items():
                em[k] = em.get(k, 0) + v
        em_txt = "、".join(f"{k} {v:,} 页" for k, v in sorted(em.items(), key=lambda kv: -kv[1])) or "无"
        pl = D / "portal_src/prod200k_empty_md.json"
        patched = json.loads(pl.read_text()) if pl.exists() else []
        patch_li = (f"<li>首轮验收另发现 <b>{len(patched)}</b> 页非广告页只有页眉 / 页码（中日泰文试卷续页在题目排完后仍出页、"
                    f"英文单栏论文少数页）：生成器已加“没有正文就重新抽版式”的保护，这些页原地重生成后复验通过"
                    f"（scripts/prod_patch.py，记录在产物目录 _patches.jsonl）。</li>") if patched else ""
        prod_html = f"""<p>4 台 64 核 CPU worker 并行，每台一组 5 种语言 × 9 类 × 1111 页，共 <b>{prod['pages']:,}</b> 页、失败 <b>{prod['errors']}</b> 页；
总计 <b>{prod['cpu_core_hours']}</b> 核·时（平均 <b>{prod['core_sec_per_page']}</b> 核·秒 / 页），最慢一组 {prod['wall_max'] / 60:.0f} 分钟跑完，产物 {prod['gb']:.0f} GB（JFS <code>processed/synthdog_doc/prod200k/</code>）。</p>
{prod_tbl}
<div class="grid g2" style="margin-top:14px"><div class="card"><h3>每页各阶段耗时（中位数，四组平均）</h3><ul>{stage_html}</ul>
<p class="note">“开页面”不含每个进程第一次启动浏览器（约 40 秒，每 400 页回收一次时重来）。</p></div>
<div class="card"><h3>验收怎么做的</h3><ul><li>键差集：按“类型 × 语言 × 序号”列出应有的 49,995 个页名，与分片里实际的页名逐个比对，缺失、多余、重复都为 0 才算过。</li>
<li>抽样读回：每组随机 100 页完整读出，JPEG 能解码且尺寸与记录一致、OmniDocBench 标注能解析、Markdown 非空（整页广告除外）。</li>
<li>Markdown 为空的页：{e(em_txt)}。全部是整页广告——按 OmniDocBench 规则广告标为 abandon、不转写，属预期行为。</li>
{patch_li}</ul></div></div>"""
    else:
        prod_html = "<p class='note'>Top-20 × 1 万页压测进行中。</p>"
    cost = P.get("cost", {})
    cost_html = "".join(f"<li>{e(k)}：<b>{e(v)}</b></li>" for k, v in cost.items())
    body = f"""
<section><h1>批量生产：速度、成本与改写模型选型</h1>
<p class="sub">渲染本身不花 API 钱，只花 CPU；钱主要花在大模型写内容包（论文、试卷、PPT、研报、教材、杂志专题与新闻编辑）。所以先把“每页要几个 CPU 核·秒”和“每页摊多少 token”分开测清楚，再按任务给内容包选性价比最高的模型。</p></section>
<section><h2>渲染速度（同一批页面，不同配置）</h2>{btbl}
<p class="note">“实耗 CPU”是所有子进程（Python + Chromium）真实消耗的核·秒，不是申请核数 × 时间。第一阶段的“7.3 核·秒 / 页”是按申请核数折算的。</p>
<div class="grid g2" style="margin-top:14px"><div class="card"><h3>做了哪些优化</h3><ul>
<li>浏览器常驻：每个进程只启动一次 Chromium，跨批复用、每 400 页回收（原来每 6 页就重启一次）。</li>
<li>输出改为大分片：每批页面写成一个 zstd 压缩的 Parquet 分片（图像 JPEG 字节 + 标注 + Markdown + 元数据），不再每页 4 个小文件。</li>
<li>JPEG 截图、OpenCV 单线程：避免几十个进程互相抢线程。</li>
<li>分阶段计时：排版 JS 只要约 30 毫秒；真正耗时的是截图编码、图像退化与解码 —— 下一步优化方向。</li></ul></div>
<div class="card"><h3>结论</h3><ul><li>单台机器上进程数 = 核数（64）最好：96 进程反而更慢，互相抢占。</li>
<li>更高并发靠多台横向扩展：下面的 20 万页压测就是 4 台 × 64 进程 = <b>256 路并发</b>，各台互不依赖，吞吐线性叠加（约 98 页 / 秒）。</li>
<li>单台 64 核每小时约 8~10 万页；渲染不是瓶颈，瓶颈在 LLM 内容包（见下）。</li></ul></div></div></section>
<section><h2>Top-20 × 每语种 1 万页压测</h2>{prod_html}</section>
<section><h2>内容包改写模型选型（bake-off）</h2>
<p>同样的提示词和真实种子文本，7 个难语种（阿拉伯、印地、孟加拉、日、泰、繁中、德）× 3 类任务（论文、试卷、新闻编辑）× 每格 10 包；评委不评自家模型（Opus 评 GPT / DeepSeek / Gemini / Step / Qwen，Gemini 评 Sonnet），A/B 位置随机。</p>
{botbl}
<p class="note">{e(bo.get("conclusion", ""))}</p></section>
<section><h2>成本模型</h2><div class="card"><ul>{cost_html}</ul></div></section>
"""
    page(portal, "production.html", "批量生产", body)


def build_noreuse(portal):
    """The no-reuse content library and its 10 % pilot (packs-1129): what was built, the acceptance checks, cost."""
    import collections  # noqa: PLC0415
    P = D / "packs-1129"

    def load(rel, default=None):
        f = P / rel
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else default
    LJ = json.loads((D / "portal_src/languages.json").read_text())["languages"]
    Lz = {r["code"]: r["zh"] for r in LJ}
    langs = "en,zh-Hans,hi,es,ar,fr,bn,pt,id,ur,ru,de,ja,vi,ko,zh-Hant,tr,fa,th,it".split(",")
    V = load("results/verify_v2.json", {})
    old = load("results/reuse_prod200k_111.json", {})
    dup = load("results/dup_detail_v2.json", {})
    audit = (load("results/audit_v2.json", {}) or {}).get("summary", {})
    excl = load("plan/exclude_eval_v2.stats.json", {})
    idx = json.loads((portal / "p2/noreuse/index.json").read_text(encoding="utf-8"))
    C2 = D / "content_v2"

    def count(lg, k):
        f = C2 / lg / f"{k}.jsonl"
        return sum(1 for _ in open(f, encoding="utf-8")) if f.exists() else 0
    kinds = [("paper", "论文"), ("exam", "试卷"), ("ppt", "PPT"), ("report", "研报"), ("lesson", "教材"),
             ("feature", "杂志专题")]
    lib_rows, lib_tot = [], collections.Counter()
    for lg in langs:
        n = {k: count(lg, k) for k, _ in kinds}
        news = sum(1 for x in open(C2 / lg / "news.jsonl", encoding="utf-8") if '"is_news": false' not in x)
        lib_tot.update(n)
        lib_tot["news"] += news
        lib_rows.append([f"<b>{e(Lz.get(lg, lg))}</b>", e(lg)] + [f"{n[k]:,}" for k, _ in kinds] + [f"{news:,}"])
    lib_tbl = table(["语言", "代码"] + [z for _, z in kinds] + ["新闻（改写后）"], lib_rows, num_cols=tuple(range(2, 9)))
    # acceptance
    rt, led = V.get("reuse_total", {}), V.get("ledger", {})
    old_t = old.get("total", {})
    ty_rows = []
    for t, z in TYPE_ZH.items():
        a, b = (old.get("by_type") or {}).get(t, {}), (V.get("reuse") or {}).get(t, {})
        ty_rows.append([f"<b>{z}</b>", f"{b.get('pages', 0):,}", fmt(a.get("dup_para_share"), 1, pct=True) + "%",
                        f"<b>{fmt(b.get('dup_para_share'), 2, pct=True)}%</b>"])
    ty_tbl = table(["版面", "试点页数", "旧做法：同规模重复率", "不复用版：重复率"], ty_rows, num_cols=(1, 2, 3))
    occ = collections.Counter()
    for r in dup.get("rows", []):
        k = "template" if r["origin"] == "template" else ("phrase" if r["origin"] == "several_packs" else "pack")
        occ[k] += r["pages"]
    ex = {"template": [], "phrase": [], "pack": []}
    for r in dup.get("rows", []):
        k = "template" if r["origin"] == "template" else ("phrase" if r["origin"] == "several_packs" else "pack")
        if len(ex[k]) < 4:
            ex[k].append(f"{Lz.get(r['lang'], r['lang'])}·{TYPE_ZH.get(r['doc_type'], r['doc_type'])}："
                         f"“{r['text'][:60]}”（{r['pages']} 页）")
    dup_tbl = table(["来源", "出现次数", "例子"], [
        ["版式自带的固定文字（考试时长、收稿日期、研报声明、“资料来源：某某证券”）", f"{occ['template']:,}",
         "<br>".join(e(x) for x in ex["template"])],
        ["不同的包写了同一句套话（“回答第 1–5 题，每题 2 分”）", f"{occ['phrase']:,}", "<br>".join(e(x) for x in ex["phrase"])],
        ["同一个包内的重复（一份试卷两个大题用了同一句答题说明等）", f"{occ['pack']:,}", "<br>".join(e(x) for x in ex["pack"])]],
        num_cols=(1,))
    au_rows = []
    for k, z in kinds + [("news", "新闻"), ("prose", "书籍正文")]:
        a = audit.get(k, {})
        au_rows.append([f"<b>{z}</b>", f"{a.get('paras', 0):,}", fmt(a.get("rate_self"), 2, pct=True) + "%",
                        fmt(a.get("rate_legacy"), 2, pct=True) + "%", fmt(a.get("rate_eval"), 2, pct=True) + "%"])
    au_tbl = table(["内容", "段落数", "库内近似重复", "与旧内容包近似重复", "与评测集近似重复"], au_rows, num_cols=(1, 2, 3, 4))
    ex_n = collections.Counter()
    rel_n = collections.Counter()
    for lg, st in excl.items():
        ex_n.update(st.get("eval_excluded") or {})
        rel_n.update(st.get("eval_released_heading_only") or {})
    zh_kind = dict(kinds + [("news", "新闻"), ("prose", "书籍正文")])
    ex_txt = "、".join(f"{zh_kind.get(k, k)} {v}" for k, v in ex_n.most_common())
    rel_txt = "、".join(f"{zh_kind.get(k, k)} {v}" for k, v in rel_n.most_common())
    # samples
    strips_html = []
    for s_ in idx["strips"]:
        cells = "".join(f'<figure><a href="p2/noreuse/l/{p["name"]}.jpg" target="_blank"><img src="p2/noreuse/s/{p["name"]}.jpg" '
                        f'loading="lazy" alt=""></a><figcaption>第 {int(p["page"] or 0) + 1} 页</figcaption></figure>'
                        for p in s_["pages"])
        strips_html.append(f'<div class="strip"><div class="sl">{e(TYPE_ZH.get(s_["doc_type"]))} · '
                           f'{e(Lz.get(s_["lang"], s_["lang"]))}</div><div class="thumbs">{cells}</div></div>')
    by = {(g["lang"], g["doc_type"]): g["name"] for g in idx["grid"]}
    grid = []
    for lg in langs:
        grid.append([f"<b>{e(Lz.get(lg, lg))}</b><br><span class='note'>{e(lg)}</span>"] +
                    [f'<a href="p2/noreuse/l/{by[(lg, t)]}.jpg" target="_blank"><img src="p2/noreuse/s/{by[(lg, t)]}.jpg" '
                     f'loading="lazy" alt=""></a>' if (lg, t) in by else "—" for t in TYPE_ZH])
    grid_tbl = table(["语言"] + list(TYPE_ZH.values()), grid)
    ends = V.get("documents_ended_at_unplaceable_item") or {}
    body = f"""
<section><h1>不复用内容库：每段文字只印一次</h1>
<p class="sub">20 万页压测数据的文字来自每语种每类 20~40 个内容包，同一个包被反复排进几百页。这一版重做了内容库：每个内容包只排成一份文档（连续多页），每条新闻只上一次版，评测集里出现过的文字不进训练数据。先做 10% 试点（20 语 × 9 类 × 111 页 ≈ 2 万页），验证分配规则、新内容质量和查重流程，之后按同一流程放大。</p>
<div class="kpis"><div class="kpi"><b>{V.get("pages", 0):,}</b>页试点，0 报错（目标 19,980）</div>
<div class="kpi"><b>{fmt(rt.get("dup_para_share"), 2, pct=True)}%</b>段落在别处再次出现（旧做法同规模 {fmt(old_t.get("dup_para_share"), 1, pct=True)}%）</div>
<div class="kpi"><b>{led.get("packs_in_two_documents", "—")} / {led.get("stories_on_two_pages", "—")}</b>同一个包进两份文档 / 同一条新闻上两次版</div>
<div class="kpi"><b>$447</b>大模型费用（公开价量级，原估 $230）</div></div></section>
<section><h2>做法：三件事</h2>
<div class="grid g3"><div class="card"><h3>1. 一个包 = 一份文档</h3><p>旧做法每页随机抽一个包、只取几段，所以同一个包会出现在几百页上。现在一个包从第一页排到最后一页：这页放不下的段落（包括被截断的半段）顺延到下一页，排完即止。一份文档用完的包不会再给别的文档。</p></div>
<div class="card"><h3>2. 每条新闻只上一次版</h3><p>报纸和杂志的简讯页从“新闻池”取稿。每个分片分到池子里互不相交的一份；一条新闻只要有任何一块印上了版面就作废，没印上的放回池子给下一页。</p></div>
<div class="card"><h3>3. 账本可核对</h3><p>每页的元数据记下它属于哪份文档、哪个包、印了哪些段落和哪几条新闻。验收脚本拿账本对照计划，逐页核对“有没有印两次、有没有印了不该印的”。</p></div></div></section>
<section><h2>验收结果</h2>
<div class="grid g2"><div class="card"><h3>账本对照</h3><ul>
<li>540 个分片全部到齐；印了 <b>{led.get("packs_printed", 0):,}</b> 个内容包、<b>{led.get("stories_printed", 0):,}</b> 条新闻。</li>
<li>同一个包进两份文档：<b>{led.get("packs_in_two_documents")}</b>；同一条新闻上两次版：<b>{led.get("stories_on_two_pages")}</b>；印了计划外的包或新闻：<b>{led.get("pages_with_pack_not_planned_for_chunk", 0) + led.get("story_not_planned_for_chunk", 0)}</b>。</li>
<li>页数比目标少 {V.get("pages_short_of_budget")} 页（0.3%），在书籍、双栏论文、杂志的 {V.get("chunks_short_of_budget")} 个分片：分到的内容排完了。</li>
<li>{sum(ends.values())} 份文档遇到一张太宽的表或太高的图，任何一页都放不下，就此收尾；没印的部分作废，不挪给别的文档。</li></ul></div>
<div class="card"><h3>重复率怎么算</h3><p>每页的正文块（不含页眉页脚、页码、图表），去掉空白差异、把数字统一成 0，长度 ≥ 40 字的算一段；同一种语言里，一段文字出现在不止一页上就算“重复”。旧做法的对照取 20 万页压测数据里每语种每类的前 111 页，规模和试点相同。</p></div></div>
{ty_tbl}
<h3 style="margin-top:18px">剩下的 {rt.get("dup_paras", 0):,} 次重复是什么</h3>
<p class="note">没有一处是同一段内容被印了两次。真实文档里这些文字本来就会重复，我们保留了它们。</p>
{dup_tbl}</section>
<section><h2>新内容库</h2>
<p class="sub">每种语言的内容包都是全新生成的：以全新的真实网页和 PDF 作为选题种子（每语约 2,400 条；英文只找到 799 条，不够的用 PDF 种子补），论文用 DeepSeek-v4.1-Flash，其余用 GPT-6.1-Sol。新闻来自 CommonCrawl 新闻网页，去重后每语 6,000 条，由 GPT-6.1-Sol 编辑成报纸稿。书籍正文来自 FinePDFs 真实 PDF（每语 600 篇），同一种语言里重复出现的样板段落只保留第一次。</p>
{lib_tbl}
<p class="note">试卷每语 60 个：新试卷平均每份只排 2.8 页（原按 4 页估算），所以在 42 个的基础上补了 18 个。试点用剩的包留给下一批：每语论文约 9 个、试卷 0~9 个、其余 3~8 个；书籍正文约 560 篇。</p>
<h3 style="margin-top:18px">生成时的质量把关</h3>
<ul><li>每个包都按类型检查结构是否完整（论文的节数、参考文献，试卷的题目数，PPT 的页数等），不合格就重试，最后一次换模型。</li>
<li>早期包常自称“虚构 / 假设”（PPT 35%、杂志 33%），提示词加了“写成真实文档”的要求，并把仍然自称虚构的 154 个包重新生成。</li>
<li>少数种子网页是博彩、色情内容，会触发 Azure 内容审核：识别后不喂给模型（5,440 个种子中去掉 53 个）。</li>
<li>DeepSeek 写论文偶尔漏一个括号，后面几节被嵌进前一节：自动修复，修不好的重新生成。另有 10 篇在节开头重抄了小节段落，渲染时只印一次，以后生成会直接拒收。</li></ul></section>
<section><h2>查重：渲染之前先查文字</h2>
{au_tbl}
<p class="note">近似重复用 MinHash（字符 5-gram、Jaccard ≥ 0.6）。试卷说明、论文作者单位与参考文献、研报声明这类各家都一样的“体裁固定文字”另算，不计入上表。</p>
<div class="card" style="margin-top:12px"><h3>和评测集隔开</h3><p>与合成评测集（bench900、bench1080）或真实评测集（release v1）有近似文字的内容，按下面的规则处理：撞上的是正文、或者长度 ≥ 80 字、或者来自真实评测集，整个包剔除（{ex_txt}）；只撞上“第一部分 选择题（10 分）”这类通用标题的放行（{rel_txt}）。</p></div></section>
<section><h2>样张：一份文档的连续几页（点击看大图）</h2>
<p class="note">同一份文档的页码连续、页眉一致；上一页没排完的段落从下一页开头接着排。报纸取同一分片的前几版，每版的新闻各不相同。</p>
{"".join(strips_html)}</section>
<section><h2>样张：每种语言 × 每类版面各一页</h2>{grid_tbl}</section>
<section><h2>中途发现并修复的问题</h2><ul>
<li>中文、日文、泰文页面里夹着的英文行不能换行（例如中文论文的英文参考文献），整段被挤出版面。修复后这类空白页从 33 页降到 0。</li>
<li>中文正文里带下标的变量（λⱼ）会把整句话变成一个公式，宽到任何一栏都放不下。现在只把变量本身转成公式。</li>
<li>同一类型不同分片里的页面名字会重复：页面名改为带上分片号。</li>
<li>研报的图表标题、教材的概念图、PPT 的照片在同一份文档的不同页上重复出现：都已改成每份文档只出现一次。</li></ul></section>
<section><h2>成本与放大</h2>
<div class="grid g2"><div class="card"><h3>这次的花费（公开价量级）</h3><ul>
<li>新闻改写 $186：原始网页里非新闻较多，为了每语凑够可用新闻，共改写约 4.9 万篇。</li>
<li>内容包 $153（含补的试卷与重新生成的包）；配图 $59；论文 / 研报的图表与公式补充 $50。</li>
<li>渲染只用 CPU：3 台 64 核机器、每台 4~8 分钟；产物 15 GB。</li></ul></div>
<div class="card"><h3>放大到 20 万页要准备什么</h3><ul>
<li>大模型费用按每页约 $0.022 线性估算，约 $4,000~4,500。</li>
<li>选题种子要扩充：10 倍规模下每语约需 2,900 条，目前约 2,400 条，英文只有 799 条。</li>
<li>每语新闻需要约 1.6 万条可用稿，书籍正文需要约 3,700 篇 PDF；当前新闻池每语 6,000 条，需要重新抓取。</li></ul></div></div>
<p class="note">产物：JFS <code>processed/synthdog_doc/noreuse_pilot/v2/shards/*.parquet</code>（540 个分片，格式同 <a href="train.html">训练数据</a> 页，元数据多一个 <code>stream</code> 字段）；内容库在 <code>/data/synthdog-doc/content_v2</code>。</p></section>
"""
    page(portal, "noreuse.html", "不复用内容库", body, extra_css=(
        "table.t td img{width:104px;border:1px solid var(--line);border-radius:4px;background:#fff}"
        ".strip{margin:14px 0}.strip .sl{font-weight:600;margin-bottom:6px}"
        ".strip .thumbs{grid-template-columns:repeat(auto-fill,minmax(130px,1fr))}"))


def build_p2(portal):
    def load(path):
        return json.loads(path.read_text()) if path.exists() else None
    nv = load(D / "packs-1129/results/verify_v2.json") or {}
    no = load(D / "packs-1129/results/reuse_prod200k_111.json") or {}
    man = load(D / "scale-2m/dataset/manifest.json")              # the 2M run (final2m.html, build_final_portal.py)
    fst = load(portal / "p2/final2m/stats.json") or {}
    f2m = "" if not man else (
        f'<div class="card"><h3><a href="final2m.html">8. 2M 正式数据集</a></h3><p>20 语 × 9 类共 {man["pages_kept"]:,} 页'
        f'（{len(man["waves"])} 批，两条车道并行约 32 小时）；内容包 / 新闻跨批重复 0，真实评测集长段落命中 0。'
        + (f'三模型抽样评审 540 页均分 {fst["overall"]:.2f} / 5；' if fst.get("overall") else "")
        + '已知问题：非拉丁语书籍正文来自 PDF 抽取、多有损坏，西文断词处的行级标注会并行（块级正确）。页面含样本浏览。</p></div>')
    m2 = load(D / "scale-2m-v2/dataset/manifest.json")           # the 2M v2 dataset (final2m_v2.html)
    f2m += "" if not m2 else (
        f'<div class="card"><h3><a href="final2m_v2.html">9. 2M 数据集 v2</a></h3><p>{m2["pages_kept"]:,} 页。书籍正文换成 FineWeb-2 '
        f'网页长文：乱码文档整篇剔除 {m2["drop_reasons"].get("book_text_garbled", 0):,} 页并补回；修三处引擎问题后重渲染约 122 万页'
        '（合并行 5.4% → 0.13%，PPT 看不见的文字、试卷页眉压题都降到 0）。CCG 三家一致同意签发。</p></div>')
    nr = (f"每个内容包只排成一份文档、每条新闻只上一次版。10% 试点 {nv.get('pages', 0):,} 页、0 报错；段落重复率 "
          f"{(nv.get('reuse_total') or {}).get('dup_para_share', 0) * 100:.2f}%（旧做法同规模 "
          f"{(no.get('total') or {}).get('dup_para_share', 0) * 100:.1f}%），剩下的主要是版式固定文字和套话。") if nv else "进行中。"
    syn = load(D / "bench/runs/bench1980/report.json")
    real = load(D / "bench/runs/real1591/report.json")
    prod = (load(D / "portal_src/production.json") or {}).get("run200k") or {}
    J = load(D / "portal_src/judge_p2.json") or {}

    def ranking(rep):
        if not rep:
            return "—"
        ms = [m for n, m in rep["models"].items() if n != "gt-oracle" and m.get("overall") is not None]
        return " &gt; ".join(f"{e(m['display'])} {m['overall']:.1f}" for m in sorted(ms, key=lambda m: -m["overall"]))
    rc = ""
    if syn and real:
        r = rank_corr({n: m["overall"] for n, m in syn["models"].items() if n != "gt-oracle"},
                      {n: m["overall"] for n, m in real["models"].items() if n != "gt-oracle"})
        if r:
            rc = f"合成集与真实集排名一致性 Spearman ρ = {r['spearman']:.2f}。"
    ev = D / "evalset/pages/manifest.jsonl"
    n_pages = n_docs = full = 0
    if ev.exists():
        import collections  # noqa: PLC0415
        man = [json.loads(x) for x in ev.read_text().splitlines() if x.strip()]
        cell = collections.defaultdict(set)
        for m in man:
            cell[(m["lang"], m["doc_type"])].add(m["doc_id"])
        n_pages, n_docs, full = len(man), len({m["doc_id"] for m in man}), sum(1 for v in cell.values() if len(v) >= 5)
    jr = ""
    if J.get("p2_r2"):
        b = J["p2_r2"]["by_judge"]
        jr = f"v7 盲评中评委把合成页误判为真的比例：Sol {b['sol']['fool_rate'] * 100:.0f}%、Opus {b['opus']['fool_rate'] * 100:.0f}%。"
    body = f"""
<section><h1>第二阶段总览</h1>
<p class="sub">在第一阶段（9 类 × 10 语、9000 页）基础上，第二阶段做六件事。每件事一个页面；方案由三位评审模型（GPT-6-Astra、Gemini-4-Argon、Claude Opus 5.5）讨论定稿，主会话实测执行。</p>
<div class="grid g3">
<div class="card"><h3><a href="languages.html">1. 语言扩展</a></h3><p>10 → 22 种：加入简繁中文、英文、日韩越泰、土耳其、波斯、意大利、波兰、荷兰；中日泰无空格断行、日文竖排、波斯 RTL 等排版能力。{jr}</p></div>
<div class="card"><h3><a href="datapool.html">2. 数据池</a></h3><p>正文主池换成 FinePDFs 真实 PDF 文本，22 语种入池，支撑开源库 Top-15 每种 ≥10 万页。</p></div>
<div class="card"><h3><a href="evalset.html">3. 真实评测集</a></h3><p>{n_pages} 页真实 PDF（{n_docs} 份文档），22 语 × 9 类中 {full} 格凑满 5 份；三模型标注 + 共识，A/B 两层许可可开源发布（单独 MR）。</p></div>
<div class="card"><h3><a href="benchmark.html">4. 模型评测</a></h3><p>合成集（22 语 1980 页）：{ranking(syn)}。<br>真实集：{ranking(real)}。{rc}</p></div>
<div class="card"><h3><a href="production.html">5. 批量生产</a></h3><p>Top-20 × 每语种 1 万页 = {prod.get('pages', 0):,} 页，4 台 64 核并行（256 路并发）{(prod.get('wall_max') or 0) / 60:.0f} 分钟、0 失败、{prod.get('core_sec_per_page', '—')} 核·秒 / 页；改写模型按任务选（论文 DeepSeek-Flash，试卷与新闻 GPT-6.1-Sol）。</p></div>
<div class="card"><h3>6. 汇总 review</h3><p>本门户即汇总；review 通过后先合并 phase2，再合并 feat/real-evalset。</p></div>
<div class="card"><h3><a href="noreuse.html">7. 不复用内容库</a></h3><p>{nr}</p></div>
{f2m}
</div></section>
"""
    page(portal, "p2.html", "第二阶段总览", body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--portal", default=str(D / "portal"))
    ap.add_argument("--only", default="p2,languages,datapool,train,noreuse,benchmark,production")
    a = ap.parse_args()
    portal = Path(a.portal)
    todo = a.only.split(",")
    if "p2" in todo:
        build_p2(portal)
    if "languages" in todo:
        build_languages(portal)
    if "datapool" in todo:
        build_datapool(portal)
    if "train" in todo:
        build_train(portal)
    if "benchmark" in todo:
        build_benchmark(portal)
    if "production" in todo:
        build_production(portal)
    if "noreuse" in todo:
        build_noreuse(portal)
    print("built", todo)


if __name__ == "__main__":
    main()
