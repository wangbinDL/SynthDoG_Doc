"""Portal page "布局框": where the 200k pages' layout boxes come from, how MinerU2.5-Pro / GPT-6.1-Sol /
PP-DocLayoutV3 boxes compare with the exact render boxes, the two review rounds, and the MinerU-22 layout layer.

Reads the summaries written by scripts/layout/report.py (and verify_layer.py) from the results directory.

  python3 scripts/build_portal_layout.py --portal /data/synthdog-doc/portal \
      --results /data/synthdog-doc/layoutbox-1129/results --viz /data/synthdog-doc/layoutbox-1129/viz
"""
import argparse
import json
import re
from pathlib import Path

from build_portal_p2 import PAGES, e, fmt, page, table

TYPE_ZH = {"ppt": "PPT", "exam": "试卷", "paper_single": "单栏论文", "paper_double": "双栏论文", "newspaper": "报纸",
           "magazine": "杂志", "book": "书籍", "textbook": "教材", "report": "研报"}
LANG_ZH = {"ar": "阿拉伯文", "ur": "乌尔都文", "fa": "波斯文", "en": "英文", "ja": "日文", "de": "德文", "hi": "印地文",
           "ko": "韩文"}
SUBSET_ZH = {"subset=clean_latin_digital": "拉丁 + 数字原生", "subset=rtl": "阿 / 乌 / 波斯（从右往左）",
             "branch=photo": "手机翻拍", "branch=scan": "扫描复印", "script=cjk": "中日韩", "script=indic": "印地 / 孟加拉",
             "script=thai": "泰文"}


def pct(x, d=1):
    return "—" if x is None else f"{x * 100:.{d}f}%"


def load(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def kpis(items):
    cells = "".join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{lab}</div></div>' for v, lab in items)
    return f'<div class="kpis">{cells}</div>'


def build(portal, res, viz):
    S = load(res / "summary.json", {})
    syn_all = S["m_syn_all"]["systems"]
    syn_sol = S["m_syn_sol"]["systems"]
    odb_all = S["m_odb_all"]["systems"]
    odb_c = load(res / "m_odb_sol_common.json")["systems"]
    real = S["m_real_all"]["systems"]
    agree = load(res / "agree_syn_final.json")["systems"]
    agree_all = S["agree_syn_all"]["systems"]
    agree_sol = S["agree_syn_sol"]["systems"]
    lo = S["agree_syn_layoutonly"]["systems"]["mineru_layout_only"]
    conv = S["mineru_conventions"]
    cal = load(res / "metrics_cal18_effort.json")["systems"]
    calf = load(res / "metrics_cal18.json")["systems"]
    boot = S["boot"]
    ver = load(res / "layer_verify.json")

    def ci(k, m="F1_50"):
        b = boot[k][m]
        return f'{b["diff"]:+.3f}（{b["ci95"][0]:+.3f} ~ {b["ci95"][1]:+.3f}）'

    rtl_mineru = syn_sol["MinerU"]["groups"]["subset=rtl"]
    body = []
    body.append(f"""
<section class="hero"><h1>布局框：20 万页用的是谁的框，换成 MinerU 或 GPT 会不会更好</h1>
<p class="lead">结论：<b>20 万页合成数据没有用 PaddleOCR-VL-1.6 的框，也没有用任何检测模型</b>——每个块、每一行的框都是渲染时从浏览器里量出来的精确真值。
实测把它换成 MinerU2.5-Pro 或 GPT-6.1-Sol 的框都会<b>更差</b>；真正有用的是保留真值几何、把类别和容器约定对齐真实训练包用的 MinerU 22 类（方案 D）。
这一版 20 万页标注层已经产出，同时存下了 MinerU2.5-Pro 对每页的原始检测框。</p>
{kpis([
    ("0", "20 万页生产中用到的检测模型框"),
    (f'{syn_all["MinerU"]["F1_75"]:.3f} / {syn_sol["Sol"]["F1_75"]:.3f}', "MinerU / Sol 框对精确真值的 F1@0.75"),
    (pct(rtl_mineru["c_lost"], 0), "MinerU 在阿/乌/波斯文页丢失或错分的字"),
    (pct(syn_sol["Sol"]["c_clip"], 0), "Sol 框会切到的字（边界偏紧）"),
    (f'{agree["D"]["groups"]["subset=clean_latin_digital"]["F1c_50"]:.3f}', "方案 D 与 MinerU 类别约定的一致度（干净子集）"),
    ("199,980" if ver and ver.get("status") == "PASS" else "生产中", "已产出 MinerU 22 类标注层的页数"),
])}
</section>""")

    body.append("""
<section><h2>一、先说结论（三层）</h2>
<div class="cols3">
<div class="card"><h3>① 大白话</h3>
<p>合成数据像是"照着答案印出来的练习册"：每个字印在哪里，印的时候就知道，所以框是<b>精确答案</b>。
MinerU、PaddleOCR、GPT 这些模型是"考生"，它们画的框是<b>答题</b>，总会有偏差。
用考生的答案去替换标准答案，只会让练习册变差。</p>
<p>真实训练包里的版面题是 MinerU 出的，它有自己的一套"叫法"（比如列表要多套一个大框、公式编号算进公式框）。
我们要做的是让合成数据<b>用同一套叫法</b>，而框的位置继续用精确答案。</p></div>
<div class="card"><h3>② 负责人版：设计与取舍</h3>
<ul>
<li><b>几何不动，约定对齐</b>：MinerU 只用来"给精确框起名字、分组"，从不移动框（方案 D）。</li>
<li><b>跟 MinerU 的约定，不跟它的错误</b>：列表容器、公式编号并框、页眉 logo、图表细分跟 MinerU；
阿/乌/波斯文段落被它拆成逐行、含行内公式的整行被它当公式、标题层级判错，这些坚持真值。</li>
<li><b>Sol 只适合"认类别"，不适合"画框"</b>：类别一致 0.97、阿拉伯文也稳，但边界偏紧、切字 11%，20 万页还要约 $3.4k 和两三天，且部分英文报刊页稳定 503。</li>
<li><b>需要您把关</b>：下游效果还没训练验证；建议在试点里加"无合成 layout / A / D / 直接用 MinerU 框（B）"四臂对照。</li>
</ul></div>
<div class="card"><h3>③ 术语版</h3>
<p>渲染真值 = DOM <code>getClientRects</code> 行框 / 块框（退化时随单应同步变换）；目标框体系 = MinerU2.5-Pro-2604 的 22 类、
tag 序列 schema v3（千分位整数，序列位置即阅读顺序）。评测：粗类映射后匈牙利 IoU 匹配的 P/R/F1@0.5/0.75、类别一致、
1:N 拆合率、行核心带覆盖（lost / clip）、页级配对 bootstrap。教师兼容性 = 与 MinerU 自身输出的 22 类类别感知 F1（不是质量分）。</p></div>
</div></section>""")

    body.append("""
<section><h2>二、事实核查：框到底从哪来</h2>
""" + table(["用在哪里", "框从哪来", "说明"], [
        ["20 万页生产（prod200k）与第一阶段 9000 页", "渲染引擎量出的精确真值", "OmniDocBench 16 类；扫描 / 翻拍退化时框随图像做同一个几何变换"],
        ["真实多语种评测集 1,883 页", "PP-DocLayoutV3 候选框 + PDF 文字层", "三个大模型只在带编号的框上合并 / 拆分 / 改类 / 排序，不画坐标"],
        ["模型评测里 PaddleOCR-VL-1.6 的推理", "PP-DocLayoutV3（它自带的版面模型）", "这是该模型自己的两阶段流程"],
        ["团队真实训练包 1M×5 的 layout 任务", "MinerU2.5-Pro（22 类）", "上游 3,826 万页逐页核查为 MinerU 系，零 PaddleOCR"],
    ]) + "</section>")

    rows = []
    for n, lab in (("MinerU", "MinerU2.5-Pro（与真实包同一服务）"), ("PP", "PP-DocLayoutV3（PaddleOCR-VL-1.6 配套）")):
        s = syn_all[n]
        rows.append([lab, "1980", fmt(s["F1_50"], 3), fmt(s["F1_75"], 3), fmt(s["mIoU50"], 3), fmt(s["cls_agree"], 3),
                     pct(s["c_lost"]), pct(s["c_clip"])])
    for n, lab in (("MinerU", "MinerU2.5-Pro"), ("PP", "PP-DocLayoutV3"), ("Sol", "GPT-6.1-Sol（high，像素坐标）")):
        s = syn_sol[n]
        rows.append([lab, "434", fmt(s["F1_50"], 3), fmt(s["F1_75"], 3), fmt(s["mIoU50"], 3), fmt(s["cls_agree"], 3),
                     pct(s["c_lost"]), pct(s["c_clip"])])
    rows.append(["渲染真值（A / D 的几何）", "1980", "1.000", "1.000", "1.000", "—", "0", "0"])
    sub = []
    for g in ("subset=clean_latin_digital", "subset=rtl", "branch=photo", "branch=scan", "script=cjk", "script=indic",
              "script=thai"):
        r = [SUBSET_ZH[g], str(syn_sol["MinerU"]["groups"][g]["pages"])]
        for n in ("MinerU", "PP", "Sol"):
            v = syn_sol[n]["groups"][g]
            r.append(f'{v["F1_50"]:.3f} / {v["F1_75"]:.3f} / {pct(v.get("c_lost"))} / {pct(v.get("c_clip"))}')
        sub.append(r)
    body.append(f"""
<section><h2>三、合成页：对精确真值的几何与类别</h2>
<p class="note">合成评测集 1,980 页（22 语 × 9 类 × 10 页，与训练数据同模板但不进训练）；Sol 用其中分层抽样 434 页（每格 2 页，翻拍 / 报纸 / 双栏 / 从右往左补到 ≥ 56 页）。
lost = 文字行中心不在任何文字类框内的字符占比（丢字，或被错分进公式 / 图片框）；clip = 行的核心带（行高 15%~85%）未被框 98% 包住的字符占比（裁块会切字）。</p>
{table(["系统", "页", "F1@0.5", "F1@0.75", "匹配 IoU", "粗类一致", "lost", "clip"], rows, num_cols=(1, 2, 3, 4, 5, 6, 7))}
<p>配对差（95% 置信区间）：MinerU − PP：F1@0.5 {ci("syn_all MinerU-PP")}，F1@0.75 {ci("syn_all MinerU-PP", "F1_75")}；
Sol − MinerU：F1@0.5 {ci("syn_sol Sol-MinerU")}，F1@0.75 {ci("syn_sol Sol-MinerU", "F1_75")}。
Sol 找块、认类最好，但边界最不准。</p>
<h3>分层（434 页样本；每格为 F1@0.5 / F1@0.75 / lost / clip）</h3>
{table(["子集", "页", "MinerU2.5-Pro", "PP-DocLayoutV3", "GPT-6.1-Sol"], sub, num_cols=(1,))}
<p class="note">全量 1,980 页里 MinerU 在试卷页 F1@0.5 只有 {syn_all["MinerU"]["groups"]["doc_type=exam"]["F1_50"]:.3f}（lost {pct(syn_all["MinerU"]["groups"]["doc_type=exam"]["c_lost"])}）：
乌尔都 / 阿拉伯试卷的题干因含行内公式被整行判成 equation。MinerU 在从右往左文字上把 {pct(conv["multi_line_text_block_split_into_2plus_mineru_text_boxes"]["rtl"]["rate"], 1)} 的多行段落拆成逐行框（拉丁 {pct(conv["multi_line_text_block_split_into_2plus_mineru_text_boxes"]["latin_cyr"]["rate"], 1)}）。</p>
</section>""")

    rows = []
    for n, lab in (("MinerU", "MinerU2.5-Pro"), ("PP", "PP-DocLayoutV3")):
        s = odb_all[n]
        rows.append([lab, "1651", fmt(s["F1_50"], 3), fmt(s["F1_75"], 3), fmt(s["cls_agree"], 3)])
    for n, lab in (("MinerU", "MinerU2.5-Pro"), ("PP", "PP-DocLayoutV3"), ("Sol", "GPT-6.1-Sol")):
        s = odb_c[n]
        rows.append([lab + "（Sol 成功的 200 页）", "200", fmt(s["F1_50"], 3), fmt(s["F1_75"], 3), fmt(s["cls_agree"], 3)])
    rr = []
    for n, lab in (("MinerU", "MinerU2.5-Pro"), ("PP", "PP-DocLayoutV3（真值的框源）")):
        s = real[n]
        g = s["groups"]
        rr.append([lab, fmt(s["F1_50"], 3), fmt(g["script=latin_cyr"]["F1_50"], 3), fmt(g["script=cjk"]["F1_50"], 3),
                   fmt(g["script=rtl"]["F1_50"], 3), f'{s["pred_boxes"]:,} / {s["gt_boxes"]:,}'])
    body.append(f"""
<section><h2>四、真实页</h2>
<h3>官方 OmniDocBench 1,651 页（人工真值）</h3>
{table(["系统", "页", "F1@0.5", "F1@0.75", "粗类一致"], rows, num_cols=(1, 2, 3, 4))}
<p>MinerU − PP：F1@0.5 {ci("odb_all MinerU-PP")}，F1@0.75 {ci("odb_all MinerU-PP", "F1_75")}——在真实页上 MinerU 的框也不如 PP 准（PPT、彩色教材、试卷、笔记差距最大）。
Sol 在 212 页样本里有 12 页英文杂志 / 报纸两轮都返回 503，计为空页；只看它成功的 200 页，F1@0.75 仍最低。</p>
<h3>真实多语种评测集 1,883 页（只作参照）</h3>
<p class="note">这套集合的真值框本身就取自 PP-DocLayoutV3（PP 对它 F1@0.5 = {real["PP"]["F1_50"]:.3f}），不能用来比 PP 和 MinerU 谁更准，只看 MinerU 的行为：
它在从右往左文字上同样把段落拆成逐行，框数多出 {real["MinerU"]["pred_boxes"] / real["MinerU"]["gt_boxes"] - 1:.0%}。</p>
{table(["系统", "F1@0.5", "拉丁", "中日韩", "阿/乌/波斯", "预测框 / 真值框"], rr, num_cols=(1, 2, 3, 4))}
</section>""")

    rows = []
    for n, lab, src in (("A", "A：真值 + 规则映射", agree_all), ("D", "D：真值几何 + MinerU 约定（采用）", agree),
                        ("D_pad", "D_pad：D 再左右安全外扩约 0.1 行高", agree),
                        ("PP", "PP-DocLayoutV3（映射到 22 类）", agree_all)):
        s = src[n]
        c = s["groups"]["subset=clean_latin_digital"]
        rows.append([lab, fmt(s["F1_50"], 3), fmt(s["F1_75"], 3), fmt(s["type_agree"], 3), fmt(s["F1c_50"], 3),
                     fmt(c["F1_50"], 3), fmt(c["type_agree"], 3), fmt(c["F1c_50"], 3)])
    s = agree_sol["Sol"]
    rows.append(["GPT-6.1-Sol（434 页）", fmt(s["F1_50"], 3), fmt(s["F1_75"], 3), fmt(s["type_agree"], 3),
                 fmt(s["F1c_50"], 3), "—", "—", "—"])
    body.append(f"""
<section><h2>五、和 MinerU 自己的输出有多像（教师兼容性，不是质量分）</h2>
<p>真实训练包的版面标签都出自 MinerU，所以合成标签"像不像 MinerU"决定两类数据能不能用同一套约定混训。注意 MinerU 自己会错，
所以这一栏越高不等于越准；从右往左页上大家都只有约 0.57，是因为 MinerU 把段落拆成了逐行。</p>
{table(["候选", "全部 F1@0.5", "F1@0.75", "类型一致", "类别感知 F1", "干净子集 F1@0.5", "类型一致", "类别感知 F1"], rows,
       num_cols=(1, 2, 3, 4, 5, 6, 7))}
<p class="note">参照：MinerU 只跑版面检测（单次调用）与完整两阶段流程的块一致 F1@0.5 = {lo["F1_50"]:.3f}（命名归一后类型一致 0.998），吞吐约 9.7 页/秒/卡 vs 两阶段 0.8~1.8，
所以 20 万页的"中间布局检测框"用版面检测产出。历史记录：上游 MinerU 系标签与重跑 MinerU2.5-Pro 之间 F1@0.5 = 0.844（114 页）。</p>
</section>""")

    rows = [["0~1000 网格坐标", "medium", fmt(calf["sol_norm"]["F1_50"], 3), fmt(calf["sol_norm"]["F1_75"], 3), "≈$0.012", "16 秒"],
            ["像素坐标", "medium", fmt(cal["sol_medium"]["F1_50"], 3), fmt(cal["sol_medium"]["F1_75"], 3), "$0.012", "16 秒"],
            ["像素坐标", "high", fmt(cal["sol_high"]["F1_50"], 3), fmt(cal["sol_high"]["F1_75"], 3), "$0.017", "25 秒"],
            ["像素坐标", "max", fmt(cal["sol_max"]["F1_50"], 3), fmt(cal["sol_max"]["F1_75"], 3), "$0.059", "110 秒"]]
    body.append(f"""
<section><h2>六、给 GPT-6.1-Sol 的公平机会</h2>
<p>先在 18 页上调提示：坐标格式影响最大，力度提到 max 没有收益。正式样本用 high + 像素坐标。成本按公开价量级估算。</p>
{table(["坐标格式", "力度", "F1@0.5", "F1@0.75", "每页成本", "每页耗时"], rows, num_cols=(2, 3))}
</section>""")

    ce = conv["gt_category_to_mineru_type"]
    body.append(f"""
<section><h2>七、MinerU 的约定和问题（方案 D 的规则来源）</h2>
<ul>
<li><b>列表</b>：每一项是单独的 text 框，最后再追加一个包住全部项的 list 框（{conv["lists"]["list_boxes"]} 个 list 框全部如此）。D 用成员真值框的并集造这个容器，要求成员在阅读顺序上连续、并集里不含别的块。</li>
<li><b>公式编号</b>：{conv["equation_number"].get("inside_equation", 0)} / {sum(conv["equation_number"].values())} 个编号在 MinerU 的公式框内。D 把同行编号并入公式框（并框不得吞入其他块）。</li>
<li><b>图形</b>：真值的 figure 被 MinerU 叫作 image {ce["figure"].get("image", 0)} 个、chart {ce["figure"].get("chart", 0)} 个、页眉 logo（header）{ce["figure"].get("header", 0)} 个。D 沿用这些命名。</li>
<li><b>旋转</b>：1980 页中 35 块 90/270 度，都是试卷页边竖排注释；D 只在真值框高宽比 &gt; 1.5 时沿用角度。</li>
<li><b>不跟的</b>：标题层级（MinerU 把 882 个真值标题判成正文）、含行内公式的整行判 equation（MinerU 1,128 个 vs 真值 411 个）、从右往左段落逐行拆分。</li>
</ul></section>""")

    vz = sorted(Path(viz).glob("*.jpg"))
    out = portal / "p2" / "layout"
    out.mkdir(parents=True, exist_ok=True)
    figs = []
    from PIL import Image  # noqa: PLC0415
    for p in vz:
        dst = out / p.name
        im = Image.open(p).convert("RGB")
        im.thumbnail((2000, 760))
        im.save(dst, quality=80)
        t, lang = p.stem.split("__")[:2]
        figs.append(f'<figure class="wide"><a href="p2/layout/{e(p.name)}" target="_blank"><img loading="lazy" '
                    f'src="p2/layout/{e(p.name)}" alt="{e(p.stem)}"></a><figcaption>{e(TYPE_ZH.get(t, t))} · '
                    f'{e(LANG_ZH.get(lang, lang))}（{e(p.stem)}）：从左到右 D（渲染真值框，MinerU 22 类）/ MinerU2.5-Pro / '
                    f'GPT-6.1-Sol / PP-DocLayoutV3，括号内为框数</figcaption></figure>')
    body.append(f"""
<section><h2>八、同一页上四种框</h2>
<p class="note">颜色：蓝 = 正文、红 = 标题、青 = 列表、紫 = 公式、绿 = 图 / 图表、橙 = 表格、灰 = 页眉页脚页码、品红 = 侧栏 / 广告。点击看大图。</p>
<div class="figs">{"".join(figs)}</div></section>""")

    body.append("""
<section><h2>九、三个最强模型的两轮评审（CCG）</h2>
<p class="note">GPT-6-Astra（max）、Gemini 4 Argon（high，该入口的最高档）、Claude Opus 5.5（max）。Opus 在 max 档两轮都因输出预算用尽而截断（没有正文），按记录降到 xhigh 重跑后完成，已如实标注。</p>
""" + table(["轮次", "GPT-6-Astra", "Gemini 4 Argon", "Claude Opus 5.5（xhigh）"], [
        ["第一轮（只看事实与方案，未看实测）", "框是渲染真值，不应整体换成预测框；先做 A 基线与 D 小批试点；Sol 暂不全量",
         "D 胜出；不选 P 和 C；Sol 只做 set-of-mark 改类", "做 D 的轻量版；Sol 只在编号真值框上改歧义类；预期 Sol 整页出框会被淘汰"],
        ["第二轮（看实测）", "支持 D，不整体换框；默认 D 不加外扩；layout_detect 可用；Sol 不跑 20 万页；下游对照要加 B 臂",
         "强力支持 D；默认 D；Sol 明确不做；补列表 / 并框 / 旋转断言，给 MinerU 原始框打置信标记",
         "支持 D，不换 MinerU / Sol 框；倾向默认外扩（D_pad）；跟 MinerU 的约定、不跟它的错误；下游加 B 臂与 D/D_pad 对照"],
    ]) + """
<p>采纳：默认 D（两票），外扩量作为每块可选字段 <code>pad_x</code> 存下（满足第三票，下游对照再定）；列表 / 并框 / 旋转规则按评审意见加了防呆；
MinerU 原始框附逐页一致率与 <code>mineru_degraded</code> 标记，明确不按一致率过滤真值标签。</p>
</section>""")

    if ver:
        vrows = [["源页数 / 标注层行数", f'{ver["source_pages"]:,} / {ver["layer_rows"]:,}'],
                 ["缺失 / 多余 / 重复", f'{ver["missing"]} / {ver["extra"]} / {ver["duplicate_names"]}'],
                 ["tag 序列用团队解析器逐页解析、词表、坐标、阅读顺序", "问题 0" if not ver["problems"] else e(ver["problems"])],
                 ["有 MinerU 原始框的页", f'{ver["mineru_present"]:,}（{pct(ver["mineru_present_rate"], 2)}）'],
                 ["tag 序列长度（字符，中位 / P99 / 最大）", " / ".join(f"{v:,}" for v in ver["tagseq_chars_p50_p99_max"])],
                 ["验收", "通过" if ver["status"] == "PASS" else "未通过"]]
        bs = ver["block_source"]
        vrows.append(["块来源", f'真值直接映射 {bs.get("gt", 0):,} / 取 MinerU 命名 {bs.get("gt+mineru_type", 0):,} / '
                               f'list 容器 {bs.get("gt_union+mineru_list", 0):,}'])
        off = load(res / "offpage_pages.json")
        if off:
            t = off["totals"]
            vrows.append(["被翻拍透视推出画面的真值块", f'整块出画面 {t["blocks_dropped"]} 块（已丢弃）；部分出画面 {t["blocks_partly"]} 块 / '
                                             f'{t["pages_partly"]} 页（保留，Markdown 里这些文字图中只看得到一部分）'])
        vtab = table(["检查", "结果"], vrows)
        ag = ver["mineru_agree_f1_by_lang"]
        dg = ver["mineru_degraded_pages_by_lang"]
        lang_rows = [[e(k), fmt(v, 3), f"{dg.get(k, 0):,}"] for k, v in sorted(ag.items(), key=lambda kv: kv[1])]
        vtab += ("<h3>MinerU 原始框与 D 的逐页一致率（按语种，升序）</h3>" +
                 table(["语种", "平均类别感知 F1@0.5", "mineru_degraded 页数（一致率 < 0.7）"], lang_rows, num_cols=(1, 2)))
        tc = ver["type_counts"]
        tdist = "、".join(f"{k} {v:,}" for k, v in list(tc.items())[:12])
    else:
        vtab = '<p class="note">生产中，验收结果稍后更新。</p>'
        tdist = "—"
    body.append(f"""
<section><h2>十、20 万页版本（方案 D）</h2>
<p>位置：JFS <code>processed/synthdog_doc/prod200k_layout/</code>，不复制图像，按页名与原 parquet 关联。</p>
<ul>
<li><code>mineru_layout/</code>：MinerU2.5-Pro（ocr-serve v11）对 199,980 页的原始版面检测框，即"中间布局检测框"；4 张 H800，约 37 页/秒。</li>
<li><code>layer/</code>：每页的 <code>layout_blocks</code>（D：真值几何 + 22 类 + 来源标记 + 可选 <code>pad_x</code>）、<code>layout_tagseq</code>（layout 任务答案）、
<code>mineru_layout</code>、<code>mineru_agree_f1</code> / <code>mineru_degraded</code>、<code>image_sha256</code> 等。</li>
</ul>
{vtab}
<p class="note">类别分布：{tdist}。</p>
</section>""")

    body.append("""
<section><h2>十一、局限与下一步</h2>
<ul>
<li>下游效果未验证：建议在 Qwen3.5-4B 试点里加 layout 任务四臂对照（无合成 layout / A / D / B），同底座、同步数、多种子，在 ODB 人工真值与从右往左子集上分报。</li>
<li>翻拍页的框是透视四边形的外接矩形，相邻块会有少量重叠；需要精确裁块时用 odb 里的四点框。</li>
<li>图表细分和广告区命名目前依赖 MinerU；生成器下一版可在渲染时直接导出列表、图表 / 照片、旋转等细类，不再需要 MinerU 兜底。</li>
<li>第一阶段 9,000 页（v6）还没有这一层，补跑约 10 分钟。</li>
<li>真实评测集的框源若要从 PP 换成别的模型，需要单独评估：本页数据显示在真实页上 PP 比 MinerU 更准。</li>
</ul></section>""")

    page(portal, "layout.html", "布局框", "\n".join(body), extra_css="""
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:14px 0}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px;box-shadow:var(--shadow)}
.kpi .v{font-size:22px;font-weight:700;color:var(--pri);font-variant-numeric:tabular-nums}
.kpi .l{font-size:12.5px;color:var(--muted)}
.cols3{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card h3{margin-top:0}
.figs{display:grid;gap:14px}
figure.wide{margin:0} figure.wide img{width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
figure.wide figcaption{font-size:12.5px;color:var(--muted)}
.lead{font-size:16px}
""")


def patch_nav(portal):
    """add the 布局框 link to the navigation of the pages already on the portal (idempotent)."""
    link = '<a href="layout.html">布局框</a>'
    for f, _ in PAGES:
        p = portal / f
        if f == "layout.html" or not p.exists():
            continue
        s = p.read_text(encoding="utf-8")
        if 'href="layout.html"' in s:
            continue
        s2 = re.sub(r'(<a href="production\.html"[^>]*>批量生产</a>)', r"\1" + link, s, count=1)
        if s2 != s:
            p.write_text(s2, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--portal", default="/data/synthdog-doc/portal")
    ap.add_argument("--results", default="/data/synthdog-doc/layoutbox-1129/results")
    ap.add_argument("--viz", default="/data/synthdog-doc/layoutbox-1129/viz")
    a = ap.parse_args()
    portal = Path(a.portal)
    build(portal, Path(a.results), Path(a.viz))
    patch_nav(portal)
    print("layout.html written")


if __name__ == "__main__":
    main()
