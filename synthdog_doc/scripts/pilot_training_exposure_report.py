"""Render comparable training counts from the small, verified final exposure reports."""

import csv
import html
import io
from collections import Counter, defaultdict

ARMS = {"A_real_synth": "A", "B_synth": "B", "C_synth_elements": "C"}
SOURCES = {"real": "真实", "synthetic": "合成", "elements": "合成"}
TASKS = {
    "markdown": "整页 Markdown",
    "layout": "整页布局",
    "text": "文字",
    "formula": "公式",
    "table": "表格",
}
LANGS = {
    "ar": "阿拉伯语",
    "bn": "孟加拉语",
    "de": "德语",
    "en": "英语",
    "es": "西班牙语",
    "fa": "波斯语",
    "fr": "法语",
    "hi": "印地语",
    "id": "印度尼西亚语",
    "it": "意大利语",
    "ja": "日语",
    "ko": "韩语",
    "pt": "葡萄牙语",
    "ru": "俄语",
    "th": "泰语",
    "tr": "土耳其语",
    "ur": "乌尔都语",
    "vi": "越南语",
    "zh-Hans": "简体中文",
    "zh-Hant": "繁体中文",
}
KINDS = {
    "book": "书籍",
    "exam": "试卷",
    "magazine": "杂志",
    "newspaper": "报纸",
    "paper_double": "双栏论文",
    "paper_single": "单栏论文",
    "ppt": "幻灯片",
    "report": "研报",
    "textbook": "教材",
}
FIELDS = ("unpadded_examples", "padding_reads", "reads", "supervised_tokens")
PORTAL = "https://mmdata-wb.iap.platform.shaipower.com/docintel/synthdog-doc"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def csv_bytes(rows):
    buf = io.StringIO(newline="")
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def extract(reports):
    sums, per_task, cells, seen, counts = [], [], [], set(), {}
    arms = [ARMS[d["arm"]] for d in reports]
    need(
        arms in (["B", "C"], ["A", "B", "C"]),
        "expected a B/C or completed A/B/C report",
    )
    need(
        len({d["plan_sha256"] for d in reports})
        == len({d["mix_sha256"] for d in reports})
        == 1,
        "cannot combine different training populations",
    )
    cells.append(
        [
            "组",
            "来源",
            "语言",
            "语言代码",
            "文档类型",
            "类型代码",
            "训练任务",
            "未补齐样本",
            "补齐读取",
            "实际读取",
            "监督输出token",
        ]
    )
    for group, d in zip(arms, reports):
        by = defaultdict(Counter)
        lookup = {}
        for v in d["cells"]:
            source, task, lang, kind = (
                v[k] for k in ("source", "task", "language", "document_type")
            )
            key = (source, task, lang, kind)
            need(
                key not in lookup
                and source in SOURCES
                and task in TASKS
                and all(type(v[k]) is int and v[k] >= 0 for k in FIELDS)
                and v["reads"] == v["unpadded_examples"] + v["padding_reads"] > 0
                and v["supervised_tokens"] >= v["reads"],
                "duplicate or inconsistent training cell",
            )
            need(
                (
                    (
                        source == "real"
                        and group == "A"
                        and lang is None
                        and kind is None
                    )
                    or (
                        source != "real"
                        and lang in LANGS
                        and kind in KINDS
                        and (
                            (source == "synthetic" and task == "markdown")
                            or (
                                group == "C"
                                and source == "elements"
                                and task != "markdown"
                            )
                        )
                    )
                ),
                "unbound source label",
            )
            lookup[key] = v
            by[(source, task)].update({k: v[k] for k in FIELDS})
        expected = {("synthetic", "markdown")}
        if group == "C":
            expected |= {("elements", t) for t in TASKS if t != "markdown"}
        if group == "A":
            expected |= {("real", t) for t in TASKS}
        need(set(by) == expected, "training tasks differ")
        full = by["synthetic", "markdown"]
        reads = d["total_reads"]
        tokens = d["all_supervised_tokens"]
        need(
            full["unpadded_examples"] == d["distinct_synthetic_full_pages"]
            and reads == d["steps"] * 256
            and reads == sum(t["reads"] for t in by.values())
            and tokens == sum(t["supervised_tokens"] for t in by.values()),
            "failed group marginal check",
        )
        page_pops = {
            (lang, k): lookup["synthetic", "markdown", lang, k]["unpadded_examples"]
            for lang in LANGS
            for k in KINDS
        }
        if counts:
            need(
                counts == page_pops, "full-page populations differ by language or type"
            )
        counts = page_pops
        sums.append(
            [
                group,
                f"{d['distinct_synthetic_full_pages']:,}",
                f"{full['reads']:,}",
                f"{by.get(('elements', 'layout'), {}).get('reads', 0):,}",
                f"{sum(v['reads'] for (s, t), v in by.items() if s == 'elements' and t != 'layout'):,}",
                f"{sum(v['reads'] for (s, t), v in by.items() if s == 'real'):,}",
                f"{reads:,}",
                f"{tokens:,}",
            ]
        )
        for src, task in sorted(
            by, key=lambda pair: (pair[0] == "real", list(TASKS).index(pair[1]))
        ):
            n = by[src, task]
            label = TASKS[task] + (
                "裁块" if src == "elements" and task != "layout" else ""
            )
            per_task.append(
                [
                    group,
                    SOURCES[src] + " · " + label,
                    f"{n['unpadded_examples']:,}",
                    f"{n['reads']:,}",
                    f"{n['reads'] / reads:.2%}",
                    f"{n['supervised_tokens']:,}",
                    f"{n['supervised_tokens'] / tokens:.2%}",
                ]
            )
            # For a completed group a missing crop-type cell is an observed zero.
            grid = (
                [(None, None)]
                if src == "real"
                else [(lang, k) for lang in LANGS for k in KINDS]
            )
            for lang, kind in grid:
                v = lookup.get((src, task, lang, kind), {})
                cells.append(
                    [
                        group,
                        SOURCES[src],
                        LANGS.get(lang, ""),
                        lang or "",
                        KINDS.get(kind, ""),
                        kind or "",
                        label,
                        *(v.get(k, 0) for k in FIELDS),
                    ]
                )
        seen.add(group)
    return sums, per_task, csv_bytes(cells), seen


def render(reports):
    summary, tasks, detail, groups = extract(reports)
    suffix = "abc" if "A" in groups else "bc"
    filename = "training-inputs-" + suffix + ".csv"
    title = "Qwen3.5-4B 各训练配方实际读了什么"
    note = (
        "A、B、C 均已通过最终训练用量核查。"
        if "A" in groups
        else "已核验 B、C 两组全程读取。A 的最终用量待训练验收；中途已读多少，见评测主页带步数的记录。"
    )
    units = "同一张图可以贡献整页、布局和多个裁块。独立合成页数按原始页面去重，三组共用相同页面；其余读取次数含补齐批次的重复样本。"
    explanation = "“读取占比”和“监督 token 占比”的分母分别是该组全部读取、全部监督输出 token。两者反映训练数据和目标长度，不能据此推断梯度贡献或某项数据带来的分数变化。"
    reach = "语言和文档类型取自生成器对原页的标注，裁块沿用其原页标签。CSV 包含 20 种语言或书写体系、9 类；已完训组未出现的裁块组合记为零，真实五任务未标这些语言和类型。"
    heads1 = [
        "训练组",
        "独立合成整页",
        "合成整页读取",
        "合成布局读取",
        "合成裁块读取",
        "真实五任务读取",
        "全部读取",
        "监督输出 token",
    ]
    heads2 = [
        "训练组",
        "任务",
        "未补齐样本",
        "实际读取",
        "读取占比",
        "监督输出 token",
        "监督 token 占比",
    ]

    def table(headers, rows):
        def row(tag, values):
            return (
                "<tr>"
                + "".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in values)
                + "</tr>"
            )

        return (
            '<div class="scroll"><table><thead>'
            + row("th", headers)
            + "</thead><tbody>"
            + "".join(row("td", r) for r in rows)
            + "</tbody></table></div>"
        )

    document = (
        f'<!doctype html><html lang="zh-CN" data-theme="light"><head><meta charset="utf-8">'
        f'<meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title>'
        '<script>try{document.documentElement.dataset.theme=localStorage.getItem("portal-theme-light-v1")==="dark"?"dark":"light"}catch(e){}</script>'
        '<style>:root,:root[data-theme="light"]{color-scheme:light;--bg:#fff;--fg:#173047;--rule:#d8e0e7;--link:#075a9c;--th:#eef5fa}'
        ':root[data-theme="dark"]{color-scheme:dark;--bg:#19252e;--fg:#f2f6f8;--rule:#46596a;--link:#8ac7ff;--th:#243644}'
        "body{max-width:76rem;margin:2rem auto;padding:0 1rem;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,sans-serif}"
        "a{color:var(--link)}button{float:right}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}"
        "th,td{border-bottom:1px solid var(--rule);padding:.45rem .7rem;text-align:right;white-space:nowrap}th{background:var(--th)}"
        "th:first-child,td:first-child{text-align:left}h1,h2{line-height:1.3}</style></head><body>"
        '<button id="theme" type="button" aria-label="切换明暗主题">切换主题</button>'
        f'<nav><a href="../benchmark.html#pilot-training-data">返回评测主页</a></nav><h1>{title}</h1><p>{note}</p>'
        f"<h2>按训练组</h2><p>{units}</p>"
        + table(heads1, summary)
        + f"<h2>按任务</h2><p>{explanation}</p>"
        + table(heads2, tasks)
        + f'<p><a download="{filename}" href="{filename}">下载按组、语言、文档类型和任务拆分的 CSV</a></p><p>{reach}</p>'
        '<script>document.getElementById("theme").onclick=()=>{const e=document.documentElement;e.dataset.theme=e.dataset.theme==="dark"?"light":"dark";try{localStorage.setItem("portal-theme-light-v1",e.dataset.theme)}catch(x){}}</script></body></html>'
    )

    def md(head, rows):
        return [
            "| " + " | ".join(head) + " |",
            "|" + "|".join("---" for _ in head) + "|",
            *["| " + " | ".join(r) + " |" for r in rows],
        ]

    markdown = "\n".join(
        [
            f"# {title}",
            "",
            note,
            "",
            units,
            "",
            *md(heads1, summary),
            "",
            explanation,
            "",
            *md(heads2, tasks),
            "",
            f"[按语言、文档类型和任务下载完整 CSV]({PORTAL}/pilot-progress/{filename})。{reach}",
            "",
        ]
    )
    return filename, detail, document.encode(), markdown.encode()
