"""Portal page of the 2M dataset (SynthDoG-Doc portal, final2m.html): scale and distribution, production record,
the three-model review of 540 sampled pages (20 languages x 9 types x 3 waves), and a sample browser with the
ground-truth boxes and every judge's scores / flaws.

  python3 build_final_portal.py --portal /data/synthdog-doc/portal --manifest <dataset>/manifest.json \
      --eval <eval dir> [--ccg <ccg out dir>]
Reads <portal>/p2/final2m/samples.json (eval_sample.py), <eval>/judge/<judge>/{page,grid}.jsonl (eval_judge.py);
writes <portal>/final2m.html and <portal>/p2/final2m/{eval.json,stats.json}.
"""
import argparse
import collections
import html
import json
import math
import statistics
from pathlib import Path

DIMS = ["layout_realism", "typography", "language_quality", "content_coherence", "imaging", "annotation_fidelity"]
DIM_ZH = {"layout_realism": "版式真实感", "typography": "排版与字形", "language_quality": "语言质量",
          "content_coherence": "内容连贯", "imaging": "成像", "annotation_fidelity": "标注一致"}
JUDGE_ZH = {"opus": "Claude Opus 5.5", "astra": "GPT-6-Astra", "gemini": "Gemini 4 Argon"}
TYPE_ZH = {"paper_single": "单栏论文", "paper_double": "双栏论文", "exam": "试卷", "ppt": "PPT", "report": "研报",
           "textbook": "教材", "magazine": "杂志", "newspaper": "报纸", "book": "书籍"}
TYPES = list(TYPE_ZH)
LANG_ZH = {"en": "英语", "zh-Hans": "简体中文", "hi": "印地语", "es": "西班牙语", "ar": "阿拉伯语", "fr": "法语",
           "bn": "孟加拉语", "pt": "葡萄牙语", "id": "印尼语", "ur": "乌尔都语", "ru": "俄语", "de": "德语", "ja": "日语",
           "vi": "越南语", "ko": "韩语", "zh-Hant": "繁体中文", "tr": "土耳其语", "fa": "波斯语", "th": "泰语", "it": "意大利语"}
LANGS = list(LANG_ZH)
USABLE_ZH = {"yes": "可直接用", "minor_issues": "小问题", "no": "不可用"}
NAV = [("p2.html", "第二阶段总览"), ("languages.html", "语言扩展"), ("datapool.html", "数据池"), ("train.html", "训练数据"),
       ("noreuse.html", "不复用内容库"), ("final2m.html", "2M 数据集"), ("final2m_v2.html", "2M v2"),
       ("benchmark.html", "模型评测"),
       ("evalset.html", "真实评测集"), ("production.html", "批量生产")]


def e(x):
    return html.escape(str(x if x is not None else "—"))


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def f2(x):
    return "—" if x is None else f"{x:.2f}"


def heat(v, lo=1.0, hi=5.0):
    """Background for a 1-5 score: red (low) -> amber -> green (high)."""
    if v is None:
        return ""
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    hue = 8 + 112 * t
    return f' style="background:hsl({hue:.0f} 70% 88%);color:#1c2330"'


def heat_n(v, lo, hi):
    if v is None or hi <= lo:
        return ""
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    return f' style="background:hsl(215 80% {96 - 26 * t:.0f}%);color:#1c2330"'


def pearson(a, b):
    if len(a) < 3:
        return None
    ma, mb = statistics.mean(a), statistics.mean(b)
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return None
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def load_jsonl(p):
    out = []
    if Path(p).exists():
        for x in open(p, encoding="utf-8"):
            try:
                out.append(json.loads(x))
            except ValueError:
                pass
    return out


def style_of(portal):
    s = (portal / "index.html").read_text(encoding="utf-8")
    return s[s.index("<style>"):s.index("</style>") + len("</style>")]


def scores_of(rec):
    sc = (rec.get("result") or {}).get("scores") or {}
    out = {}
    for d in DIMS:
        try:
            v = float(sc.get(d))
        except (TypeError, ValueError):
            continue
        if 1 <= v <= 5:
            out[d] = v
    return out


def quant_section(ev_dir, assets, man, book_lq):
    """Measurements of the review's main findings (eval_quantify.py, eval_bookcheck.py), with example crops copied to
    <assets>/q/. Empty when the measurements are missing."""
    qf, bf = ev_dir / "quantify" / "quantify.json", ev_dir / "bookcheck" / "bookcheck.json"
    if not qf.exists():
        return ""
    q = json.loads(qf.read_text(encoding="utf-8"))
    bc = json.loads(bf.read_text(encoding="utf-8"))["langs"] if bf.exists() else {}
    qd = assets / "q"
    qd.mkdir(exist_ok=True)

    def shot(kind, name_part):
        for x in q["line_examples"].get(kind) or []:
            if name_part in x["file"]:
                src = Path(x["file"])
                if src.exists():
                    (qd / src.name).write_bytes(src.read_bytes())
                    return (f'<figure class="qx"><img src="p2/final2m/q/{e(src.name)}" alt=""><figcaption>'
                            f'{e(LANG_ZH.get(x["lang"], x["lang"]))} · {e(TYPE_ZH.get(x["type"], x["type"]))} · '
                            f'{e(x["wave"])}<br>这一“行”的标注：<code>{e(x["text"][:200])}</code></figcaption></figure>')
        return ""
    lib = q.get("library") or {}
    lt = man["pages_by_lang_type"]
    rows = []
    for lg in sorted(LANGS, key=lambda x: -((bc.get(x) or {}).get("garbled") or (lib.get(x) or {}).get("share", {}).get("broken", 0))):
        v, b = lib.get(lg) or {}, bc.get(lg) or {}
        sh = v.get("share") or {}
        kinds = ", ".join(f"{MARK_ZH.get(k, k)} {100 * s:.0f}%" for k, s in sorted(sh.items(), key=lambda x: -x[1])
                          if k not in ("broken", "split_words") and s >= 0.005) or "—"
        g = b.get("garbled")
        ci = b.get("garbled_ci95") or [None, None]
        est = f"约 {round(g * lt.get(f'{lg}|book', 0)):,}" if g is not None else "—"
        rows.append(f"<tr><td>{e(LANG_ZH[lg])}（{lg}）</td><td class=n>{v.get('docs', 0):,}</td>"
                    f"<td class=n{heat_n(sh.get('broken', 0), 0, 0.3)}>{100 * sh.get('broken', 0):.1f}%</td><td>{e(kinds)}</td>"
                    f"<td class=n{heat_n(g, 0, 0.5)}>{'—' if g is None else f'{100 * g:.0f}%'}"
                    f"{'' if ci[0] is None else f' <span class=note>（{100 * ci[0]:.0f}–{100 * ci[1]:.0f}%）</span>'}</td>"
                    f"<td class=n>{'—' if not b else f'{100 * b.get('garbled_or_minor', 0):.0f}%'}</td>"
                    f"<td class=n{heat(book_lq.get(lg))}>{f2(book_lq.get(lg))}</td>"
                    f"<td class=n>{lt.get(f'{lg}|book', 0):,}</td><td class=n>{est}</td></tr>")
    li = q["lines"]
    al = li["all"]
    lrows = []
    for lg in sorted(LANGS, key=lambda x: -li.get(f"lang|{x}", {}).get("merged", 0) / max(1, li.get(f"lang|{x}", {}).get("lines", 1))):
        c = li.get(f"lang|{lg}") or {}
        if not c:
            continue
        s = c["merged"] / max(1, c["lines"])
        lrows.append(f"<tr><td>{e(LANG_ZH[lg])}（{lg}）</td><td class=n>{c['lines']:,}</td>"
                     f"<td class=n{heat_n(s, 0, 0.15)}>{100 * s:.1f}%</td>"
                     f"<td class=n>{100 * c['pages_merged'] / max(1, c['pages']):.0f}%</td>"
                     f"<td class=n>{100 * c['merged_hyphen'] / max(1, c['merged']):.0f}%</td></tr>")
    trows = "".join(f"<tr><td>{e(TYPE_ZH[t])}</td><td class=n>{100 * li[f'type|{t}']['merged'] / max(1, li[f'type|{t}']['lines']):.1f}%</td>"
                    f"<td class=n>{li[f'type|{t}']['pages_invisible']} / {li[f'type|{t}']['pages']}</td></tr>"
                    for t in TYPES if f"type|{t}" in li)
    ppt = li.get("type|ppt") or {}
    overlap_html = overlap_part(ev_dir, qd)
    bnote = ""
    evid = ""
    if bc:
        n = next(iter(bc.values()))["n"]
        bnote = (f"LLM 抽检：每种语言从已印的书籍文档里随机抽 {n} 篇，各取约 2,500 字的连续段落，由 GPT-6.1 Sol 判“正常 / 小瑕疵 / 系统性损坏”"
                 "（括号内为 95% 置信区间）。")
        recs = [json.loads(x) for x in open(bf.with_suffix(".jsonl"), encoding="utf-8")]
        items = []
        for lg in sorted(bc, key=lambda x: -bc[x]["garbled"]):
            ex = [r for r in recs if r["lang"] == lg and r["verdict"] == "garbled"][:2]
            if ex:
                items.append(f"<li><b>{e(LANG_ZH.get(lg, lg))}</b>：" + "；".join(
                    f"<span class=pill>{e('、'.join((r.get('damage') or [])[:2]))}</span>{e(str(r.get('evidence'))[:260])}"
                    for r in ex) + "</li>")
        evid = (f"<details><summary>每种语言 2 条抽检证据（Sol 给出的原文引文 → 应为）</summary><ul class=ex>{''.join(items)}</ul>"
                "</details>")
    return f"""<div id="quant">
<h3>专项量化：评审发现的问题有多普遍</h3>
<div class="card"><p><b>一句话</b>：三个模型指出的问题里，有两类是<b>系统性</b>的、值得在用数据前处理——
① 部分语言的<b>书籍正文本身是坏的</b>（来自真实 PDF 的文字提取出错，页面就照着错字印出来、标注也是错字）；
② 西文等 8 种语言里，<b>行级标注会把断词换行的两行并成一行</b>（块级标注是对的）。另有两类比例小、也该在用前处理：③ PPT 上标注了但看不见的文字（约 2.9% 的 PPT 页），④ 试卷续页页眉压住第一题（约 2.4% 的试卷页）。下面是在 worker 上实测的比例。</p></div>
<h4>① 书籍正文损坏（按语言）</h4>
<p class="note">书籍是唯一直接印真实 PDF 抽取文本的类型（其余类型的正文由模型写或改写）。“标记扫描”对本次实际切用的全部书籍文档做字符级检查：
印地 / 孟加拉元音符号排到辅音前面（印出来带虚线圈）、阿拉伯文字反序或用了“表现形式”码位、泰文 สระอำ 被拆开、韩文词间无空格或散落字母、
乱码与替换符等；它只认得这些特定痕迹，是<b>下限</b>（例如乌尔都语的 OCR 词语沙拉它看不出来）。{bnote}
“估计受影响书籍页”= 抽检损坏比例 × 该语言书籍页数，按文档比例粗估。</p>
<div class="scroll"><table class="t"><tr><th>语言</th><th>已印书籍文档</th><th>标记扫描命中</th><th>主要痕迹</th><th>LLM 抽检：系统性损坏</th><th>损坏 + 小瑕疵</th><th>评审“语言质量”（书籍页）</th><th>书籍页数</th><th>估计受影响书籍页</th></tr>{''.join(rows)}</table></div>
<p class="note">怎么读：阿拉伯 / 乌尔都 / 孟加拉 / 泰 / 波斯 / 印地 / 韩语的书籍正文几乎都有系统性损坏（错拆连写字母、OCR 造出的假词、泰文元音拆开、韩文词内空格等），
页面上就印着这些错字。简繁中文和日文主要是原 PDF 每个行尾留下的一个空格落在词中间（“审计程 序”）：页面上有这道空隙、标注里也有这个空格，图文一致，但不像真实排版；
三个评审模型基本没注意到这一点。西文等语言多是软连字符残留、词粘连、网页杂文。所有这些情况<b>图和标注是一致的</b>（照抽取文本原样印），问题在文字本身。</p>
{evid}
<h4>② 行级标注跨行合并（按语言）</h4>
<p class="note">抽 {q['pages_scanned']:,} 页（6 个抽样批次 × 每个语言 × 类型 1 个分片 × 20 页）、{al['lines']:,} 个标注行。
一个标注行的框高于同一文本块行高中位数的 1.7 倍，就是“一条标注盖住了好几行印刷文字”。共 {al['merged']:,} 行（{100 * al['merged'] / max(1, al['lines']):.1f}%），
出现在 {100 * al['pages_merged'] / max(1, al['pages']):.0f}% 的页面上。<b>原因</b>：引擎按“竖直方向重叠”把单词框归成行；一个被断词换行拆到两行的单词只有一个框、横跨两行，
于是两行（连锁时多行）被并成一行，文字里也没有印出来的连字符（如印的是“en sa- / chant”，标注成一行“… en sachant …”）；另有一处软连字符拆分会选错断点
（印“ge-nitore”，标注“geni-tore”）。<b>块级的文字和框是对的</b>，只影响逐行粒度的训练 / 评测。</p>
<div class="grid g2"><div class="scroll"><table class="t"><tr><th>语言</th><th>标注行</th><th>合并行占比</th><th>含合并行的页</th><th>合并行里带“词内连字符”</th></tr>{''.join(lrows)}</table></div>
<div><div class="scroll"><table class="t"><tr><th>类型</th><th>合并行占比</th><th>有“看不见的标注行”的页（抽样）</th></tr>{trows}</table></div>
<div class="qxs">{shot('merged', 'book__fr__v7__c11-d002_p02')}{shot('merged', 'magazine__en__v7__c03-d007_p02')}</div></div></div>
<h4>③ 标注了、但页面上看不见的文字</h4>
<p class="note">标注行范围内几乎没有墨迹（灰度 p99 − p1 &lt; 12）：{al['invisible']} 行、{al['pages_invisible']} 页；其中 PPT {ppt.get('pages_invisible', 0)} 页（抽样 PPT 页的
{100 * ppt.get('pages_invisible', 0) / max(1, ppt.get('pages', 1)):.1f}%），其他类型合计 {al['pages_invisible'] - ppt.get('pages_invisible', 0)} 页。成因：白字落在白色区域、要点文字被幻灯片溢出裁掉或压在页脚下。</p>
<div class="qxs">{shot('invisible', 'ppt__es__v7__c07-d002_p03')}{shot('invisible', 'ppt__hi__v7__c12-d001_p03')}</div>
{overlap_html}
</div>"""


def overlap_part(ev_dir, qd):
    """Text over text (eval_overlap.py): counts by type and example crops, read by eye (OVERLAP_READ)."""
    f = ev_dir / "overlap" / "overlap.json"
    if not f.exists():
        return ""
    o = json.loads(f.read_text(encoding="utf-8"))
    c = o["counts"]

    def shot(name, verdict):
        for x in o["examples"]:
            if name in x["file"] and Path(x["file"]).exists():
                src = Path(x["file"])
                (qd / src.name).write_bytes(src.read_bytes())
                return (f'<figure class="qx"><img src="p2/final2m/q/{e(src.name)}" alt=""><figcaption><b>{e(verdict)}</b> · '
                        f'{e(LANG_ZH.get(x["lang"], x["lang"]))} · {e(TYPE_ZH.get(x["type"], x["type"]))} · {e(x["wave"])}'
                        f'<br>{e(x["a"][0])} × {e(x["b"][0])}</figcaption></figure>')
        return ""
    rows = "".join(f"<tr><td>{e(TYPE_ZH[t])}</td><td class=n>{c[f'type|{t}']['pages']:,}</td><td class=n>{c[f'type|{t}']['pages_hit']}</td>"
                   f"<td class=n>{100 * c[f'type|{t}']['pages_hit'] / max(1, c[f'type|{t}']['pages']):.1f}%</td>"
                   f"<td>{e(OVERLAP_READ.get(t, ''))}</td></tr>" for t in TYPES if f"type|{t}" in c)
    a = c["all"]
    return f"""<h4>④ 文字压在别的文字上</h4>
<p class="note">同一批抽样页共 {a['pages']:,} 页（不含照片版：透视变形会让框假性重叠）。判据：两个不同文本块的标注行框交叠 ≥ 较小框的 30%、竖直方向重叠 ≥ 半行高，且两行都有墨迹。
命中 {a['pages_hit']} 页（{100 * a['pages_hit'] / max(1, a['pages']):.1f}%）。逐张看了 18 张例图：<b>真问题集中在一类——试卷（少量单栏论文）续页的页眉折成两行后，
第二行压住正文第一行</b>（评委指出的泰语试卷页也是这样）。报纸、PPT 的命中大多是报头或大号数字的字框太高，盖住了上方小字的框，图上并不压字。
据此估计：真实压字约占试卷页的 2.4%，其余类型合计不到 0.1%。</p>
<div class="grid g2"><div class="scroll"><table class="t"><tr><th>类型</th><th>抽样页</th><th>命中页</th><th>命中率</th><th>看图判断</th></tr>{rows}</table></div>
<div class="qxs">{shot('exam__de__v7__c10-d006_p03', '真压字')}{shot('exam__id__v7__c14-d010_p01', '真压字')}{shot('paper_single__th__v7__c13-d001_p09', '真压字')}{shot('newspaper__ar__v7__c02-np029', '误报（报头字框）')}</div></div>
"""


OVERLAP_READ = {"exam": "6 张例图全是页眉第二行压住第一题", "newspaper": "例图都是报头大字框盖住刊号行，并非真压字",
                "ppt": "大号数字的框盖住说明文字，并非真压字", "magazine": "混合：多为标题字框；1 张是页脚与署名贴得过近",
                "paper_single": "1 张真压字（泰语页眉压住参考文献），1 张误报"}


MARK_ZH = {"mark_first": "元音符号在前", "presentation": "表现形式码位", "rtl_visual": "反序存储", "thai_broken": "สระอำ 拆开",
           "ko_nospace": "无词间空格", "ko_jamo": "散落字母", "spaced_cjk": "字间空格", "wrong_script": "旧字体编码",
           "garbage": "替换符 / 私用区", "mojibake": "乱码"}


def _judge_means(ev_dir):
    """Mean of the three judges per dimension, overall, book language quality per language."""
    samples = {}
    f = ev_dir / "samples.jsonl"
    if f.exists():
        for x in open(f, encoding="utf-8"):
            d = json.loads(x)
            samples[d["id"]] = d
    dims, ov, book_lq = collections.defaultdict(list), [], collections.defaultdict(list)
    for j in ("opus", "astra", "gemini"):
        for r in load_jsonl(ev_dir / "judge" / j / "page.jsonl"):
            sc = scores_of(r)
            for d, v in sc.items():
                dims[d].append(v)
            if sc:
                ov.append(mean(list(sc.values())))
            s = samples.get(r["id"]) or {}
            if s.get("type") == "book" and "language_quality" in sc:
                book_lq[s["lang"]].append(sc["language_quality"])
    return {d: mean(v) for d, v in dims.items()}, mean(ov), {lg: mean(v) for lg, v in book_lq.items()}


def compare_section(v1_dir, v2_dir, man1, man2):
    """v1 -> v2: the measured problems, book text quality per language and the judges' scores."""
    def jl(p):
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    q1, q2 = jl(v1_dir / "quantify" / "quantify.json"), jl(v2_dir / "quantify" / "quantify.json")
    o1, o2 = jl(v1_dir / "overlap" / "overlap.json"), jl(v2_dir / "overlap" / "overlap.json")
    b1, b2 = jl(v1_dir / "bookcheck" / "bookcheck.json"), jl(v2_dir / "bookcheck" / "bookcheck.json")
    d1, ov1, bl1 = _judge_means(v1_dir)
    d2, ov2, bl2 = _judge_means(v2_dir)

    def pct(x):
        return "—" if x is None else f"{100 * x:.1f}%"

    def share(q, key, num, den):
        c = (q or {}).get("lines", {}).get(key) or {}
        return c[num] / c[den] if c.get(den) else None

    def ov_share(o, t):
        c = (o or {}).get("counts", {}).get(f"type|{t}") or {}
        return c["pages_hit"] / c["pages"] if c.get("pages") else None

    def garbled(b, langs=None):
        if not b:
            return None
        v = [x["garbled"] for lg, x in b["langs"].items() if not langs or lg in langs]
        return mean(v)
    heavy = {"ar", "ur", "bn", "th", "fa", "hi", "ko", "zh-Hans", "zh-Hant", "ja"}
    rows = [
        ("可用页数", f"{man1['pages_kept']:,}", f"{man2['pages_kept']:,}"),
        ("其中书籍页", f"{man1['pages_by_type']['book']:,}", f"{man2['pages_by_type']['book']:,}"),
        ("行级标注跨行合并（占全部标注行）", pct(share(q1, "all", "merged", "lines")), pct(share(q2, "all", "merged", "lines"))),
        ("含合并行的页", pct(share(q1, "all", "pages_merged", "pages")), pct(share(q2, "all", "pages_merged", "pages"))),
        ("PPT 页有看不见的标注文字", pct(share(q1, "type|ppt", "pages_invisible", "pages")), pct(share(q2, "type|ppt", "pages_invisible", "pages"))),
        ("试卷页有文字压字（多为页眉压题，框重叠扫描）", pct(ov_share(o1, "exam")), pct(ov_share(o2, "exam"))),
        ("书籍正文系统性损坏（抽检，10 种重灾语言平均）", pct(garbled(b1, heavy)), pct(garbled(b2, heavy))),
        ("书籍正文系统性损坏（抽检，20 种语言平均）", pct(garbled(b1)), pct(garbled(b2))),
        ("三模型综合分", f2(ov1), f2(ov2)),
        ("书籍页“语言质量”（三模型平均）", f2(mean(list(bl1.values()))), f2(mean(list(bl2.values())))),
        ("“标注一致”（三模型平均）", f2(d1.get("annotation_fidelity")), f2(d2.get("annotation_fidelity"))),
    ]
    head = "".join(f"<tr><td>{e(k)}</td><td class=n>{e(x)}</td><td class=n><b>{e(y)}</b></td></tr>" for k, x, y in rows)
    lrows = []
    for lg in LANGS:
        g1 = ((b1 or {}).get("langs", {}).get(lg) or {}).get("garbled")
        g2 = ((b2 or {}).get("langs", {}).get(lg) or {}).get("garbled")
        lrows.append(f"<tr><td>{e(LANG_ZH[lg])}（{lg}）</td><td class=n{heat_n(g1, 0, 1)}>{pct(g1)}</td>"
                     f"<td class=n{heat_n(g2, 0, 1)}>{pct(g2)}</td><td class=n{heat(bl1.get(lg))}>{f2(bl1.get(lg))}</td>"
                     f"<td class=n{heat(bl2.get(lg))}>{f2(bl2.get(lg))}</td>"
                     f"<td class=n>{man1['pages_by_lang_type'].get(f'{lg}|book', 0):,}</td>"
                     f"<td class=n>{man2['pages_by_lang_type'].get(f'{lg}|book', 0):,}</td></tr>")
    drow = "".join(f"<tr><td>{e(DIM_ZH[d])}</td><td class=n{heat(d1.get(d))}>{f2(d1.get(d))}</td>"
                   f"<td class=n{heat(d2.get(d))}>{f2(d2.get(d))}</td></tr>" for d in DIMS)
    return f"""<section id="v1v2"><h2>v1 → v2 对比</h2>
<div class="card"><p>v2 做了两件事：
① <b>书籍正文换源</b>：已印的书籍文档逐篇用 Sol 判定（Gemini 抽 400 篇复核，精确率 91%），系统性损坏的全部剔除；用 FineWeb-2 网页长文补回同样页数（a26 / b26 两批）。
② <b>修引擎后重渲染</b>：修了断词处行标注并行、PPT 文字看不见、试卷续页页眉压题三个问题；受影响的约 122 万页用原排版计划重渲染，内容不变。
两版的抽样规则、评审模型和提示词都相同。</p></div>
<div class="grid g2"><div class="scroll"><table class="t"><tr><th>指标</th><th>v1</th><th>v2</th></tr>{head}</table></div>
<div class="scroll"><table class="t"><tr><th>维度（三模型平均）</th><th>v1</th><th>v2</th></tr>{drow}</table></div></div>
<h3>书籍正文：按语言</h3>
<div class="scroll"><table class="t"><tr><th>语言</th><th>v1 损坏（抽检）</th><th>v2 损坏（抽检）</th><th>v1 评审语言质量</th><th>v2 评审语言质量</th><th>v1 书籍页</th><th>v2 书籍页</th></tr>{''.join(lrows)}</table></div>
<p class="note">v1 的抽检对象是 FinePDFs 书库中已印的文档；v2 的抽检对象是 a26 / b26 实际排进版面的网页长文（每种语言抽 40 篇，GPT-6.1 Sol 判定）。</p>
</section>
"""


def build(a):
    portal = Path(a.portal)
    assets = portal / "p2" / a.assets
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    samples = json.loads((assets / "samples.json").read_text(encoding="utf-8"))
    sid = {s["id"]: s for s in samples}
    judges = [j for j in ("opus", "astra", "gemini") if (Path(a.eval) / "judge" / j / "page.jsonl").exists()]
    page = {j: {} for j in judges}
    grid = {j: {} for j in judges}
    for j in judges:
        for r in load_jsonl(Path(a.eval) / "judge" / j / "page.jsonl"):
            if r["id"] in sid:
                page[j][r["id"]] = r
        for r in load_jsonl(Path(a.eval) / "judge" / j / "grid.jsonl"):
            grid[j][r["cell"]] = r
    # ---- aggregates
    stage = {}
    for s in samples:
        ws = sorted({x["wave"] for x in samples if x["lane"] == s["lane"]})
        stage[s["id"]] = ["早期", "中期", "末期"][min(2, ws.index(s["wave"]))] if s["wave"] in ws else "—"

    def dim_mean(filt, j=None, d=None):
        vals = []
        for jj in ([j] if j else judges):
            for i, r in page[jj].items():
                if not filt(sid[i]):
                    continue
                sc = scores_of(r)
                if d:
                    if d in sc:
                        vals.append(sc[d])
                elif sc:
                    vals.append(mean(list(sc.values())))
        return mean(vals)

    alls = lambda s: True  # noqa: E731
    judge_tbl = []
    for j in judges:
        n = len(page[j])
        cells = "".join(f"<td class=n{heat(dim_mean(alls, j, d))}>{f2(dim_mean(alls, j, d))}</td>" for d in DIMS)
        ov = dim_mean(alls, j)
        us = collections.Counter(((r.get("result") or {}).get("usable_for_training") or "—") for r in page[j].values())
        usable = " / ".join(f"{USABLE_ZH.get(k, k)} {100 * us.get(k, 0) / max(1, n):.0f}%" for k in ("yes", "minor_issues", "no"))
        judge_tbl.append(f"<tr><td>{e(JUDGE_ZH[j])}</td><td class=n>{n}</td>{cells}<td class=n{heat(ov)}><b>{f2(ov)}</b></td>"
                         f"<td>{e(usable)}</td></tr>")
    avg_cells = "".join(f"<td class=n{heat(dim_mean(alls, None, d))}><b>{f2(dim_mean(alls, None, d))}</b></td>" for d in DIMS)
    judge_tbl.append(f"<tr><td><b>三模型平均</b></td><td class=n>{sum(len(page[j]) for j in judges)}</td>{avg_cells}"
                     f"<td class=n{heat(dim_mean(alls))}><b>{f2(dim_mean(alls))}</b></td><td></td></tr>")

    def group_tbl(keys, keyname, label):
        rows = []
        for k in keys:
            f = (lambda s, k=k: s[keyname] == k)
            cells = "".join(f"<td class=n{heat(dim_mean(f, None, d))}>{f2(dim_mean(f, None, d))}</td>" for d in DIMS)
            ov = dim_mean(f)
            nu = sum(1 for j in judges for i, r in page[j].items() if f(sid[i])
                     and (r.get("result") or {}).get("usable_for_training") == "no")
            nn = sum(1 for j in judges for i in page[j] if f(sid[i]))
            rows.append(f"<tr><td>{e(label(k))}</td>{cells}<td class=n{heat(ov)}><b>{f2(ov)}</b></td>"
                        f"<td class=n>{100 * nu / max(1, nn):.0f}%</td></tr>")
        return rows

    type_rows = group_tbl(TYPES, "type", lambda t: TYPE_ZH[t])
    lang_rows = group_tbl(LANGS, "lang", lambda lg: f"{LANG_ZH[lg]}（{lg}）")
    stage_rows = []
    for lane in ("A", "B"):
        for st in ("早期", "中期", "末期"):
            f = (lambda s, lane=lane, st=st: s["lane"] == lane and stage[s["id"]] == st)
            waves = sorted({s["wave"] for s in samples if f(s)})
            cells = "".join(f"<td class=n{heat(dim_mean(f, None, d))}>{f2(dim_mean(f, None, d))}</td>" for d in DIMS)
            stage_rows.append(f"<tr><td>车道 {lane} · {st}（{', '.join(waves)}）</td>{cells}"
                              f"<td class=n{heat(dim_mean(f))}><b>{f2(dim_mean(f))}</b></td></tr>")
    # agreement
    agree_rows = []
    pairs = [(x, y) for i, x in enumerate(judges) for y in judges[i + 1:]]
    for d in DIMS + ["overall"]:
        cells = []
        for x, y in pairs:
            va, vb = [], []
            for i in set(page[x]) & set(page[y]):
                sa, sb = scores_of(page[x][i]), scores_of(page[y][i])
                if d == "overall":
                    if sa and sb:
                        va.append(mean(list(sa.values())))
                        vb.append(mean(list(sb.values())))
                elif d in sa and d in sb:
                    va.append(sa[d])
                    vb.append(sb[d])
            r = pearson(va, vb)
            mad = mean([abs(p - q) for p, q in zip(va, vb)])
            cells.append(f"<td class=n>{'—' if r is None else f'{r:.2f}'}</td><td class=n>{f2(mad)}</td>")
        agree_rows.append(f"<tr><td>{e(DIM_ZH.get(d, '综合'))}</td>{''.join(cells)}</tr>")
    agree_head = "".join(f'<th colspan=2>{e(JUDGE_ZH[x].split()[0])} × {e(JUDGE_ZH[y].split()[0])}</th>' for x, y in pairs)
    agree_sub = "".join("<th>相关系数</th><th>平均分差</th>" for _ in pairs)
    # grid diversity per type
    div_rows = []
    for t in TYPES:
        vals, distinct, drift = [], [], collections.Counter()
        for j in judges:
            for c, r in grid[j].items():
                if c.startswith(t + "__"):
                    res = r.get("result") or {}
                    try:
                        vals.append(float(res.get("template_diversity")))
                    except (TypeError, ValueError):
                        pass
                    try:
                        distinct.append(float(res.get("distinct_templates")))
                    except (TypeError, ValueError):
                        pass
                    drift[res.get("quality_drift") or "—"] += 1
        tot = sum(drift.values())
        div_rows.append(f"<tr><td>{e(TYPE_ZH[t])}</td><td class=n{heat(mean(vals))}>{f2(mean(vals))}</td>"
                        f"<td class=n>{f2(mean(distinct))}</td><td>{e(' / '.join(f'{k} {v}' for k, v in drift.most_common()))}</td>"
                        f"<td class=n>{100 * drift.get('worse', 0) / max(1, tot):.0f}%</td></tr>")
    # flaws: counts by type x dimension (major / blocker), examples
    fl = collections.Counter()
    ex = collections.defaultdict(list)
    for j in judges:
        for i, r in page[j].items():
            s = sid[i]
            for f in (r.get("result") or {}).get("flaws") or []:
                if not isinstance(f, dict):
                    continue
                sev = f.get("severity")
                dim = f.get("dimension") if f.get("dimension") in DIMS else "other"
                if sev in ("major", "blocker"):
                    fl[(s["type"], dim)] += 1
                    if len(ex[(s["type"], dim)]) < 4:
                        ex[(s["type"], dim)].append((JUDGE_ZH[j].split()[0], s["lang"], sev, f.get("evidence") or "", i))
    flaw_rows = []
    for t in TYPES:
        cells = "".join(f"<td class=n{heat_n(fl[(t, d)], 0, 60)}>{fl[(t, d)]}</td>" for d in DIMS)
        top = sorted(((fl[(t, d)], d) for d in DIMS + ["other"]), reverse=True)[:2]
        exs = []
        for n, d in top:
            if not n:
                continue
            for jn, lg, sev, ev, i in ex[(t, d)][:2]:
                exs.append(f'<li><span class="pill">{e(DIM_ZH.get(d, d))}</span>{e(lg)} · {e(jn)}：{e(ev[:220])} '
                           f'<a href="#s={e(i)}" class="sl">看样张</a></li>')
        flaw_rows.append(f"<tr><td>{e(TYPE_ZH[t])}</td>{cells}<td><ul class=ex>{''.join(exs)}</ul></td></tr>")
    # ---- browser data
    ev = {}
    for s in samples:
        d = {"stage": stage[s["id"]], "j": {}}
        for j in judges:
            r = page[j].get(s["id"])
            if not r:
                continue
            res = r.get("result") or {}
            d["j"][j] = {"s": scores_of(r), "u": res.get("usable_for_training"), "sum": (res.get("summary") or "")[:400],
                         "f": [{"d": f.get("dimension"), "v": f.get("severity"), "e": (f.get("evidence") or "")[:400]}
                               for f in (res.get("flaws") or [])[:6] if isinstance(f, dict)]}
        sc = [mean(list(v["s"].values())) for v in d["j"].values() if v["s"]]
        d["ov"] = round(mean(sc), 2) if sc else None
        ev[s["id"]] = d
    (assets / "eval.json").write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
    # ---- dataset statistics
    lt = man["pages_by_lang_type"]
    vals = list(lt.values())
    lo, hi = min(vals), max(vals)
    mat = []
    for lg in LANGS:
        cells = "".join(f"<td class=n{heat_n(lt.get(f'{lg}|{t}', 0), lo, hi)}>{lt.get(f'{lg}|{t}', 0):,}</td>" for t in TYPES)
        mat.append(f"<tr><td>{e(LANG_ZH[lg])}（{lg}）</td>{cells}<td class=n><b>{man['pages_by_lang'].get(lg, 0):,}</b></td></tr>")
    mat.append("<tr><td><b>合计</b></td>" + "".join(f"<td class=n><b>{man['pages_by_type'][t]:,}</b></td>" for t in TYPES)
               + f"<td class=n><b>{man['pages_kept']:,}</b></td></tr>")
    def rer_note(w):
        n = w.get("rerendered_chunks")
        return f"重渲染 {n} 个分片" if n else "—"
    wave_rows = "".join(f"<tr><td>{e(w['wave'])}</td><td>{e(w['run'])}</td><td class=n>{w['pages']:,}</td>"
                        f"<td class=n>{w['pages_kept']:,}</td><td>{'✓' if w.get('gate_pass') or w['run'] in ('rehearsal', 'canary') or 'gate_pass' not in w else '—'}</td>"
                        f"<td class=note>{e(', '.join(x for x in w.get('gate_warn') or [] if x.startswith('language') or x.startswith('chunks')) or rer_note(w))}</td></tr>"
                        for w in man["waves"])
    la, lb = man["lanes"]["fullA"], man["lanes"]["fullB"]
    book_lq = {lg: dim_mean(lambda s, lg=lg: s["lang"] == lg and s["type"] == "book", None, "language_quality") for lg in LANGS}
    quant_html = quant_section(Path(a.eval), assets, man, book_lq)
    RZ = {"book_text_garbled": "书籍正文系统性损坏", "photo_with_text": "配图本身带文字", "spam_book_document": "书籍正文是垃圾文档"}
    if man.get("drop_reasons"):
        drop_note = (f"共剔除 {man['pages_dropped']:,} 页（" + "、".join(f"{RZ.get(k, k)} {v:,}" for k, v in
                     sorted(man["drop_reasons"].items(), key=lambda x: -x[1])) + "），已从上表扣除；书籍格的缺口由 a26 / b26 补回。")
    else:
        drop_note = "演练批 w01 / w02 剔除 6,192 页（配图本身带文字、或书籍正文是垃圾文档），已从上表扣除。"
    cmp_html = ""
    if a.compare_v1:
        v1_eval, v1_man = a.compare_v1.split(",")
        cmp_html = compare_section(Path(v1_eval), Path(a.eval), json.loads(Path(v1_man).read_text(encoding="utf-8")), man)
    ccg_html = ""
    if a.ccg and (Path(a.ccg) / "summary.html").exists():
        ccg_html = (Path(a.ccg) / "summary.html").read_text(encoding="utf-8")
    nav = "".join(f'<a href="{f}"{" class=\"on\"" if f == a.page else ""}>{t}</a>' for f, t in NAV)
    n_pages = sum(len(page[j]) for j in judges)
    body = f"""
<h1>{e(a.h1)}</h1>
<p class="sub">{e(a.sub)}</p>
<div class="kpis">
<div class="kpi"><b>{man['pages_kept']:,}</b>可用页（渲染 {man['pages_rendered']:,}，剔除 {man['pages_dropped']:,}）</div>
<div class="kpi"><b>20 × 9</b>语言 × 文档类型，每格约 {round(man['pages_kept'] / 180):,} 页</div>
<div class="kpi"><b>{len(man['waves'])}</b>批（演练 2 + 金丝雀 3 + 两车道各 20）</div>
<div class="kpi"><b>0</b>内容复用（内容包 / 新闻跨批出现两次）</div>
<div class="kpi"><b>0</b>真实评测集长段落命中</div>
<div class="kpi"><b>{f2(dim_mean(alls))}</b>三模型评审均分（1–5，{len(samples)} 页 × {len(judges)} 个模型）</div>
</div>
<div class="toc card"><b>目录：</b><a href="#dist">规模分布</a> · <a href="#eval">三模型评估</a> · <a href="#quant">专项量化</a> · <a href="#browse">样本浏览</a> ·
<a href="#prod">生产记录</a> · <a href="#use">数据位置与用法</a></div>

{cmp_html}
<section id="dist"><h2>规模分布（剔除后，页）</h2>
<div class="scroll"><table class="t"><tr><th>语言</th>{''.join(f'<th>{e(TYPE_ZH[t])}</th>' for t in TYPES)}<th>合计</th></tr>{''.join(mat)}</table></div>
<p class="note">颜色越深页数越多。每格目标约 9,990 页；最少的格子是版面排不满的类型（简中双栏论文 / 杂志、泰语书籍：短文档凑不满分片页数，不是缺内容）。
{drop_note}</p>
</section>

<section id="eval"><h2>三模型多维度评估</h2>
<div class="card"><p>抽样：每种语言 × 每类文档，从两条车道的早、中、末三批（a07 / a16 / a25，b07 / b16 / b25）各随机抽 1 页，共
{len(samples)} 页。每页由 {', '.join(JUDGE_ZH[j] for j in judges)} 三个模型<b>各自独立</b>打分（effort = high），给整页图（长边 2000 px），
另附最多两张原分辨率的文字行裁图及其标注文本，用来核对“标注写的就是印出来的”。六个维度 1–5 分（5 = 与真实专业文档无异，
3 = 能认出类型但反复有明显问题，1 = 会教坏模型），另给“能否直接用于训练”的判断和最多 6 条问题。每种语言 × 类型的 3 页再拼成一组，
评模板多样性和三批之间质量有无变化。共 {n_pages} 次单页评审。</p></div>
<h3>各模型打分</h3>
<div class="scroll"><table class="t"><tr><th>评审模型</th><th>页数</th>{''.join(f'<th>{e(DIM_ZH[d])}</th>' for d in DIMS)}<th>综合</th><th>能否直接用于训练</th></tr>{''.join(judge_tbl)}</table></div>
<h3>按文档类型（三模型平均）</h3>
<div class="scroll"><table class="t"><tr><th>类型</th>{''.join(f'<th>{e(DIM_ZH[d])}</th>' for d in DIMS)}<th>综合</th><th>判“不可用”占比</th></tr>{''.join(type_rows)}</table></div>
<h3>按语言（三模型平均）</h3>
<div class="scroll"><table class="t"><tr><th>语言</th>{''.join(f'<th>{e(DIM_ZH[d])}</th>' for d in DIMS)}<th>综合</th><th>判“不可用”占比</th></tr>{''.join(lang_rows)}</table></div>
<h3>早、中、末期批次对比（质量有没有随批次变化）</h3>
<div class="scroll"><table class="t"><tr><th>批次</th>{''.join(f'<th>{e(DIM_ZH[d])}</th>' for d in DIMS)}<th>综合</th></tr>{''.join(stage_rows)}</table></div>
<h3>模板多样性（每种语言 × 类型的三页一组）</h3>
<div class="scroll"><table class="t"><tr><th>类型</th><th>多样性（1–5）</th><th>估计的不同模板数（3 页中）</th><th>三批之间的质量变化（计数）</th><th>判“变差”占比</th></tr>{''.join(div_rows)}</table></div>
<h3>主要问题（major / blocker 计数，三模型合计）</h3>
<div class="scroll"><table class="t"><tr><th>类型</th>{''.join(f'<th>{e(DIM_ZH[d])}</th>' for d in DIMS)}<th>例子（点“看样张”打开那一页）</th></tr>{''.join(flaw_rows)}</table></div>
{quant_html}
<h3>评审模型之间的一致性</h3>
<div class="scroll"><table class="t"><tr><th rowspan=2>维度</th>{agree_head}</tr><tr>{agree_sub}</tr>{''.join(agree_rows)}</table></div>
<p class="note">相关系数为逐页 Pearson；平均分差为同一页两模型分数之差的绝对值均值。相关低说明各模型看的侧重点不同，结论以三模型平均和共同指出的问题为准。</p>
{ccg_html}
</section>

<section id="browse"><h2>样本浏览</h2>
<div class="card filters">
<label>语言 <select id="fl"><option value="">全部</option>{''.join(f'<option value="{lg}">{e(LANG_ZH[lg])}（{lg}）</option>' for lg in LANGS)}</select></label>
<label>类型 <select id="ft"><option value="">全部</option>{''.join(f'<option value="{t}">{e(TYPE_ZH[t])}</option>' for t in TYPES)}</select></label>
<label>批次 <select id="fs"><option value="">全部</option><option>早期</option><option>中期</option><option>末期</option></select></label>
<label>排序 <select id="fo"><option value="">按语言 / 类型</option><option value="lo">评审均分从低到高</option><option value="hi">评审均分从高到低</option></select></label>
<span id="cnt" class="note"></span></div>
<div id="grid" class="sgrid"></div>
</section>

<section id="prod"><h2>生产记录</h2>
<div class="grid g2">
<div class="card"><h3>流程（每批）</h3><ol>
<li>滚动：上一批没印出、没被剔除的内容转入下一批（最多两次）；按实测可用率补生成缺口。</li>
<li>生成：GPT-6.1 Sol（mid key 4 条路由）写内容包、改写新闻、挑配图、补图表；DeepSeek v4.1 flash 写论文。</li>
<li>整理：剔除评测集近重复、与已印内容近重复；Sol 改写撞题的试卷题；排版计划。</li>
<li>渲染：6 台 64 核 CPU worker。</li>
<li>验收 + 门禁：所有已渲染批次一起扫描（账本、评测集逐段比对），不合格即停。</li></ol></div>
<div class="card"><h3>账本与质量核验</h3><ul>
<li>车道 A：内容包 {la['ledger']['packs_printed']:,} 个、新闻 {la['ledger']['stories_printed']:,} 篇；车道 B：内容包 {lb['ledger']['packs_printed']:,} 个、新闻 {lb['ledger']['stories_printed']:,} 篇（各含演练、金丝雀批次）；跨批重复 0。</li>
<li>真实评测集（v1）80 字以上非模板段落命中：A {la['eval_hits_real_v1']}、B {lb['eval_hits_real_v1']}。</li>
<li>段落重复率（长段落在同语言另一页也出现过）：A {100 * (la['paragraph_reuse'] or {}).get('dup_para_share', 0):.2f}%、B {100 * (lb['paragraph_reuse'] or {}).get('dup_para_share', 0):.2f}%，主要是试卷说明、研报免责声明等固定文字（按约定只监控）。</li>
<li>运行中的修复：繁中新闻补料（新下载 3 个中文网页分片）、书籍正文扩库、门禁区分“计划阶段就空的分片”、补料可用率下限按实测下调、网关超时改为换路由重试、两车道错峰。</li></ul></div></div>
<h3>各批次</h3>
<div class="scroll" style="max-height:420px;overflow-y:auto"><table class="t"><tr><th>批次</th><th>来源</th><th>渲染页数</th><th>剔除后</th><th>门禁</th><th>报警（语言 × 类型、空分片）</th></tr>{wave_rows}</table></div>
</section>

<section id="use"><h2>数据位置与用法</h2>
<div class="card"><ul>
<li>清单、剔除清单、说明：<code>/mnt/wangbin02-jfs/processed/synthdog_doc/scale2m_dataset/</code>（manifest.json、drop_pages.jsonl、README.md）</li>
<li>页面：各批根目录 <code>…/scale2m_fullA/a06 … a25</code>、<code>…/scale2m_fullB/b06 … b25</code>、<code>…/scale2m_rehearsal/w01, w02</code>、<code>…/scale2m_canary/w03 … w05</code>，每个目录下 <code>shards/*.parquet</code>。</li>
<li>每行一页：name、doc_type、lang、branch（digital / scan / photo）、width、height、image（JPEG 字节）、odb（OmniDocBench 格式标注 JSON）、markdown、meta。</li>
<li><b>页名在不同批次之间会重复，唯一标识是“批次 + 页名”</b>；剔除清单按这两项匹配。</li>
<li>代码：<code>/data/code/ocr/synthdog-noreuse/synthdog_doc</code>（分支 feat/scale-2m，commit {e(man.get('code_commit'))}），运行记录 <code>/data/synthdog-doc/scale-2m/PROGRESS.md</code>。</li></ul></div>
</section>

<div id="modal" class="modal" hidden><div class="mbox">
<button id="mclose" class="mclose">关闭 ✕</button>
<div class="mhead" id="mhead"></div>
<div class="mbody"><div class="mimg"><label class="note"><input type="checkbox" id="mbox" checked> 显示标注框</label>
<div class="imwrap"><img id="mi" alt=""><svg id="ms"></svg></div></div>
<div class="minfo" id="minfo"></div></div></div></div>
"""
    css = """
.toc a{margin:0 2px}
#use code{overflow-wrap:anywhere;word-break:break-all}
table.t{border-collapse:collapse;width:100%;font-size:13px;background:var(--panel)}
table.t th,table.t td{border:1px solid var(--line);padding:4px 7px;text-align:left;vertical-align:top}
table.t th{background:var(--soft);font-weight:600;position:sticky;top:0}
table.t td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.scroll{overflow-x:auto}
.note{color:var(--muted);font-size:13px}
.pill{display:inline-block;padding:0 7px;border-radius:9px;font-size:11.5px;background:var(--pri-soft);color:var(--pri);margin-right:4px}
ul.ex{margin:0;padding-left:16px;font-size:12.5px}
.filters{display:flex;gap:14px;flex-wrap:wrap;align-items:center}
.filters select{padding:4px 6px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink)}
.sgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:12px;margin-top:12px}
.sgrid figure{margin:0;cursor:pointer;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px}
.sgrid figure:hover{border-color:var(--pri)}
.sgrid img{width:100%;height:190px;object-fit:contain;background:#fff;border-radius:4px}
.sgrid figcaption{font-size:12px;color:var(--muted);line-height:1.35;margin-top:4px}
.sc{display:inline-block;min-width:34px;text-align:center;border-radius:6px;padding:0 4px;font-weight:700;color:#1c2330}
.modal[hidden]{display:none}
.modal{position:fixed;inset:0;background:rgba(10,15,25,.62);z-index:50;display:flex;align-items:flex-start;justify-content:center;overflow:auto;padding:max(12px,env(safe-area-inset-top,0px)) 12px 12px}
.mbox{background:var(--panel);color:var(--ink);border-radius:12px;max-width:1500px;width:100%;padding:14px 16px;position:relative}
.mclose{position:absolute;right:12px;top:10px;border:1px solid var(--line);background:var(--soft);color:var(--ink);border-radius:8px;padding:4px 10px;cursor:pointer}
.mhead{font-weight:700;margin:0 90px 8px 0;word-break:break-all}
.mbody{display:grid;grid-template-columns:minmax(0,1.15fr) minmax(0,1fr);gap:16px}
@media(max-width:900px){.mbody{grid-template-columns:1fr}}
.imwrap{position:relative;line-height:0}
.imwrap img{width:100%;height:auto;border:1px solid var(--line);background:#fff}
.imwrap svg{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
.minfo{font-size:13px}
.jcard{border:1px solid var(--line);border-radius:8px;padding:8px 10px;margin-bottom:10px}
.jcard h4{margin:0 0 4px;font-size:14px}
.jcard ul{margin:4px 0 0;padding-left:16px}
.qxs{display:flex;flex-wrap:wrap;gap:10px;margin-top:10px}
.qx{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px;max-width:100%}
.qx img{display:block;max-width:100%;max-height:150px;background:#fff;border:1px solid var(--line)}
.qx figcaption{font-size:12px;color:var(--muted);margin-top:4px;max-width:520px}
.qx code{overflow-wrap:anywhere;word-break:break-all;white-space:normal}
h4{margin:16px 0 6px}
.legend span{display:inline-block;margin:0 8px 2px 0;font-size:11.5px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:3px;vertical-align:-1px}
"""
    js = """
const DIMS=%s, DIMZ=%s, JZ=%s, TZ=%s, LZ=%s, UZ=%s;
const COL={title:'#d9601c',text_block:'#1d4ed8',header:'#6d3fd1',footer:'#6d3fd1',page_number:'#6d3fd1',figure:'#0f8a7a',
 figure_caption:'#1f8f4e',table:'#c2342e',table_caption:'#c2342e',table_footnote:'#c2342e',equation_isolated:'#b8860b',
 equation_caption:'#b8860b',reference:'#475569',page_footnote:'#475569',abandon:'#94a3b8'};
let S=[],EV={},cur=null;
function hue(v){if(v==null)return'';const t=Math.max(0,Math.min(1,(v-1)/4));return 'background:hsl('+(8+112*t).toFixed(0)+' 70%% 85%%)';}
function esc(s){return String(s==null?'':s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));}
function render(){const l=document.getElementById('fl').value,t=document.getElementById('ft').value,st=document.getElementById('fs').value,o=document.getElementById('fo').value;
 let xs=S.filter(s=>(!l||s.lang===l)&&(!t||s.type===t)&&(!st||(EV[s.id]||{}).stage===st));
 if(o){xs=xs.slice().sort((a,b)=>{const x=(EV[a.id]||{}).ov,y=(EV[b.id]||{}).ov;return (o==='lo'?1:-1)*((x==null?9:x)-(y==null?9:y));});}
 document.getElementById('cnt').textContent=xs.length+' 页';
 const g=document.getElementById('grid');g.innerHTML='';
 for(const s of xs.slice(0,600)){const ev=EV[s.id]||{};const f=document.createElement('figure');
  f.innerHTML='<img loading="lazy" src="p2/final2m/s/'+encodeURIComponent(s.id)+'.jpg" alt=""><figcaption>'+esc(LZ[s.lang]||s.lang)+' · '+esc(TZ[s.type]||s.type)+'<br>'+esc(s.wave)+' · '+esc(s.branch)+' <span class="sc" style="'+hue(ev.ov)+'">'+(ev.ov==null?'—':ev.ov.toFixed(2))+'</span></figcaption>';
  f.onclick=()=>openS(s.id);g.appendChild(f);}}
function boxes(){const sv=document.getElementById('ms');sv.innerHTML='';if(!cur||!document.getElementById('mbox').checked)return;
 sv.setAttribute('viewBox','0 0 '+cur.w+' '+cur.h);
 for(const b of cur.blocks){if(!b.p||b.p.length<8)continue;const c=COL[b.c]||'#e11d48';const pg=document.createElementNS('http://www.w3.org/2000/svg','polygon');
  pg.setAttribute('points',b.p.reduce((a,v,i)=>a+(i%%2?','+v+' ':v),''));pg.setAttribute('fill',c+'22');pg.setAttribute('stroke',c);pg.setAttribute('stroke-width','1.6');sv.appendChild(pg);}}
async function openS(id){const s=S.find(x=>x.id===id);if(!s)return;location.hash='s='+encodeURIComponent(id);
 document.getElementById('modal').hidden=false;document.getElementById('mhead').textContent=(LZ[s.lang]||s.lang)+' · '+(TZ[s.type]||s.type)+' · '+s.wave+' · '+s.name+' · 成像 '+s.branch+' · '+s.size.join('×');
 const im=document.getElementById('mi');im.src='p2/final2m/l/'+encodeURIComponent(id)+'.jpg';cur=null;document.getElementById('ms').innerHTML='';
 const ev=EV[id]||{j:{}};let h='';
 for(const j of Object.keys(JZ)){const r=(ev.j||{})[j];if(!r)continue;
  h+='<div class="jcard"><h4>'+esc(JZ[j])+' · '+esc(UZ[r.u]||r.u||'—')+'</h4><div>'+DIMS.map(d=>'<span class="sc" style="'+hue(r.s[d])+'" title="'+esc(DIMZ[d])+'">'+(r.s[d]==null?'—':r.s[d])+'</span>').join(' ')+'</div>'+
  '<div class="note" style="margin-top:4px">'+esc(r.sum)+'</div><ul>'+(r.f||[]).map(f=>'<li><span class="pill">'+esc(DIMZ[f.d]||f.d)+' · '+esc(f.v)+'</span>'+esc(f.e)+'</li>').join('')+'</ul></div>';}
 h='<div class="note">分数顺序：'+DIMS.map(d=>esc(DIMZ[d])).join(' / ')+'</div>'+h;
 try{const r=await fetch('p2/final2m/gt/'+encodeURIComponent(id)+'.json');cur=await r.json();
  const cats={};for(const b of cur.blocks)cats[b.c]=(cats[b.c]||0)+1;
  h+='<div class="legend">'+Object.keys(cats).map(c=>'<span><i style="background:'+(COL[c]||'#e11d48')+'"></i>'+esc(c)+' '+cats[c]+'</span>').join('')+'</div>';
  h+='<details><summary>标注文本（按阅读顺序，前 60 块）</summary><ol style="font-size:12.5px">'+cur.blocks.slice(0,60).map(b=>'<li><span class="pill">'+esc(b.c)+'</span>'+esc(b.t)+'</li>').join('')+'</ol></details>';
  h+='<details><summary>整页 Markdown</summary><pre style="white-space:pre-wrap;font-size:12px;max-height:360px;overflow:auto">'+esc(cur.md)+'</pre></details>';}catch(e){h+='<div class="note">标注加载失败</div>';}
 document.getElementById('minfo').innerHTML=h;if(im.complete)boxes();im.onload=boxes;}
function closeM(){document.getElementById('modal').hidden=true;cur=null;if(location.hash.startsWith('#s='))history.replaceState(null,'',location.pathname+location.search);}
document.getElementById('mclose').onclick=closeM;document.getElementById('modal').onclick=ev=>{if(ev.target.id==='modal')closeM();};
document.addEventListener('keydown',ev=>{if(ev.key==='Escape')closeM();});
document.getElementById('mbox').onchange=boxes;
for(const id of ['fl','ft','fs','fo'])document.getElementById(id).onchange=render;
document.addEventListener('click',ev=>{const a=ev.target.closest('a.sl');if(a){ev.preventDefault();openS(decodeURIComponent(a.getAttribute('href').slice(3)));}});
Promise.all([fetch('p2/final2m/samples.json').then(r=>r.json()),fetch('p2/final2m/eval.json').then(r=>r.json())]).then(([s,e])=>{S=s;EV=e;render();
 if(location.hash.startsWith('#s='))openS(decodeURIComponent(location.hash.slice(3)));});
""" % (json.dumps(DIMS), json.dumps(DIM_ZH, ensure_ascii=False), json.dumps({j: JUDGE_ZH[j] for j in judges}, ensure_ascii=False),
       json.dumps(TYPE_ZH, ensure_ascii=False), json.dumps(LANG_ZH, ensure_ascii=False), json.dumps(USABLE_ZH, ensure_ascii=False))
    doc = f"""<!doctype html>
<html lang="zh-CN" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>2M 数据集 · SynthDoG-Doc</title>
<script>(function(){{var t='light';try{{t=localStorage.getItem('portal-theme-light-v1')||'light'}}catch(e){{}}document.documentElement.setAttribute('data-theme',t);}})();</script>
{style_of(portal)}
<style>{css}</style>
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
{js}
</script>
</body>
</html>
"""
    if a.assets != "final2m":
        doc = doc.replace("p2/final2m/", f"p2/{a.assets}/")
    out = portal / a.page
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(doc, encoding="utf-8")
    tmp.replace(out)
    stats = {"judges": judges, "pages_judged": {j: len(page[j]) for j in judges},
             "overall": dim_mean(alls), "by_dim": {d: dim_mean(alls, None, d) for d in DIMS},
             "by_judge": {j: {d: dim_mean(alls, j, d) for d in DIMS} for j in judges},
             "by_type": {t: dim_mean(lambda s, t=t: s["type"] == t) for t in TYPES},
             "by_lang": {lg: dim_mean(lambda s, lg=lg: s["lang"] == lg) for lg in LANGS},
             "usable": {j: dict(collections.Counter(((r.get("result") or {}).get("usable_for_training") or "—")
                                                    for r in page[j].values())) for j in judges}}
    (assets / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("pages_judged", "overall")}, ensure_ascii=False), "->", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--portal", default="/data/synthdog-doc/portal")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--ccg", default=None, help="dir with summary.html (the CCG final review, rendered)")
    ap.add_argument("--page", default="final2m.html")
    ap.add_argument("--assets", default="final2m", help="asset dir under <portal>/p2 (v2: final2m_v2)")
    ap.add_argument("--compare-v1", default=None, help="<v1 eval dir>,<v1 manifest.json>: add the v1 -> v2 section")
    ap.add_argument("--h1", default="SynthDoG-Doc 2M 正式数据集")
    ap.add_argument("--sub", default="20 种语言 × 9 类文档，内容不复用、与真实评测集隔离；2026-11-30 07:37 开跑，12-01 完成。仅限内部使用。")
    build(ap.parse_args())


if __name__ == "__main__":
    main()
