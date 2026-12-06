"""Show the three terms behind the benchmark's published overall; higher is better."""

import math
from html import escape


FIELDS = ("text_edit", "formula_cdm", "table_teds")
TITLES = ("文字正确度", "公式 CDM", "表格 TEDS")
SAMPLES = {"official1651": "official", "synthetic1980": "synthetic", "real1883": "real"}


def terms(record):
    if not record or any(record.get(f) is None for f in FIELDS):
        return None
    text, formula, table = (record[f] for f in FIELDS)
    if not all(type(v) in (int, float) and 0 <= v <= 1 for v in (text, formula, table)):
        raise ValueError("invalid ODB component")
    values = ((1 - text) * 100, formula * 100, table * 100)
    if not math.isclose(sum(values) / 3, record["overall"], rel_tol=0, abs_tol=1e-8):
        raise ValueError("components do not reconstruct the published overall")
    return values


def score_component_panel(entries, datasets, direct, compare, table):
    sections = []
    for ds, (dataset, pages) in datasets.items():
        rows, arms, counts = [], {}, None
        for row, record in entries:
            cohort, model, recipe, mode, split, _, status, overall, flag = row
            if split != dataset:
                continue
            values = terms(record) if status == "已测" else None
            if recipe == "参考模型":
                label = model + (
                    "（参考配置，8K）"
                    if cohort == "参考榜 · 英文整页 8K"
                    else "（参考配置）"
                )
            else:
                label = "Qwen3.5-4B · " + recipe.split(" · ")[0]
                if values is not None and mode == direct:
                    arms[recipe.split(" · ")[0]] = (record, values)
                if values is not None and record.get("metric_page_counts") is not None:
                    current = tuple(record["metric_page_counts"][f] for f in FIELDS)
                    if not all(type(n) is int and 0 < n <= pages for n in current) or (
                        counts is not None and current != counts
                    ):
                        raise ValueError(
                            "different page population in pilot component rows"
                        )
                    counts = current
            display = [f"{v:.2f}" for v in values] if values is not None else ["—"] * 3
            score = (
                f"{overall:.2f}" + (" †" if flag == "是" else "")
                if status == "已测"
                else "待测"
            )
            rows.append([escape(label), escape(mode), *display, score])
        if not rows:
            continue
        slug = SAMPLES[ds]
        note = ""
        if "A 组" in arms and "原模型（未微调）" in arms:
            candidate, a = arms["A 组"]
            original, b = arms["原模型（未微调）"]
            delta = compare(candidate, original)
            if delta is not None:
                changes = [v - base for v, base in zip(a, b, strict=True)]
                i = max(range(3), key=lambda j: abs(changes[j]))
                note = (
                    f"<p>A 整页直出相对同配置底座：综合分 {delta:+.2f}；变化最大的分项是{TITLES[i]}，"
                    f"从 {b[i]:.2f} 到 {a[i]:.2f}（{changes[i]:+.2f}），按三项等权折合综合分 "
                    f"{changes[i] / 3:+.2f}。这是对分差的拆解，不能据此判断是哪类训练数据起了作用。</p>"
                )
        denominators = (
            ""
            if counts is None
            else (
                '<p class="note">试点中计入文字、公式、表格分数的页数分别为 '
                + "、".join(f"{v:,}" for v in counts)
                + "；单页可以同时计入不同分项。</p>"
            )
        )
        links = " · ".join(
            f'<a href="pilot-progress/model-comparison.html?set={slug}&amp;case={kind}#examples">{title}</a>'
            for kind, title in zip(
                ("text", "formula", "table"),
                ("正文原页", "公式原页", "表格原页"),
                strict=True,
            )
        )
        sections.append(
            f'<details id="components-{slug}"><summary>{escape(dataset)} · {pages:,} 页</summary>'
            + note
            + denominators
            + table(
                ["模型 / 训练配方", "推理方式", *TITLES, "综合分"],
                rows,
                num_cols=(2, 3, 4, 5),
            )
            + f"<p>在同一张图上比较实际预测：{links}。</p></details>"
        )
    if not sections:
        return ""
    return (
        '<h3 id="score-components">综合分拆开看：文字、公式、表格</h3>'
        "<p>各项均按 0–100 展示，越高越好。文字正确度为 1 减标准化编辑距离，再乘 100；"
        "公式和表格使用 CDM、TEDS。三项按未舍入值等权平均；阅读顺序不计入综合分。"
        "† 表示评分发生回退或降级，对应页仍计入。— 表示该分项未发布。</p>"
        + "".join(sections)
    )
