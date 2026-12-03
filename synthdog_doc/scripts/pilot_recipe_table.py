"""Show the frozen training populations separately from observed progress and scores."""
import hashlib
import json
import sys


# A used the shuffled version; B/C used the original. These are the manifest
# digests in A16's training admission and the accepted B/C checkpoints.
FROZEN = {
    "recipes_remixed.json": "b8a9362a8b99647244efc79b1610256f1327e4afb4dab9d05a203114fefcdeb0",
    "recipes_frozen.json": "9b2745881a0c7cb0764602821bdb9e6256e9c9c547d2580b88422298eb943f5a",
}
TASKS = {"text", "formula", "table", "layout", "markdown"}


def composition(remixed, original):
    """The two manifests must describe the same one-pass population before padding."""
    if (remixed["status"] != "frozen" or original["status"] != "frozen"
            or remixed["database_sha256"] != original["database_sha256"]
            or remixed["common_synthetic_pages"] != original["common_synthetic_pages"]):
        raise ValueError("training populations differ")
    pages = original["common_synthetic_pages"]
    a, b, c = (remixed["arms"]["A_real_synth"], original["arms"]["B_synth"],
               original["arms"]["C_synth_elements"])
    if type(pages) is not int or pages <= 0 or set(a["task_counts"]) != TASKS:
        raise ValueError("unexpected training tasks")
    for arm in (a, b, c):
        counts = arm["task_counts"]
        if (any(type(n) is not int or n < 0 for n in counts.values())
                or sum(counts.values()) != arm["unique_rows"]
                or arm["training_rows"] != arm["unique_rows"] + arm["tail_repeats"]):
            raise ValueError("unique examples do not reconcile with the training budget")
    tasks = c["task_counts"]
    if (b["task_counts"] != {"markdown": pages} or a["task_counts"]["markdown"] < pages
            or set(tasks) != TASKS or tasks["markdown"] != pages or tasks["layout"] != pages):
        raise ValueError("common full-page examples or C layouts differ")
    rows = [
        ("现有真实样本：五项任务合计", a["unique_rows"] - pages, 0, 0),
        ("新增合成：整页图 → Markdown", pages, pages, pages),
        ("新增合成：整页图 → 布局标注", 0, 0, pages),
        ("新增合成：文字裁块 → 文字", 0, 0, tasks["text"]),
        ("新增合成：公式裁块 → LaTeX", 0, 0, tasks["formula"]),
        ("新增合成：表格裁块 → HTML", 0, 0, tasks["table"]),
    ]
    totals = tuple(arm["unique_rows"] for arm in (a, b, c))
    if tuple(map(sum, zip(*(row[1:] for row in rows)))) != totals:
        raise ValueError("training recipe columns do not add up")
    return [*rows, ("有效训练样本合计", *totals)]


def pilot_recipe_table(root, table):
    try:
        manifests = []
        for name, digest in FROZEN.items():
            raw = (root / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"unexpected frozen recipe: {name}")
            manifests.append(json.loads(raw))
        rows = composition(*manifests)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Skipping pilot recipe counts: {exc}", file=sys.stderr)
        return ""
    data = [[name, *(f"{n:,}" for n in counts)] for name, *counts in rows]
    real_layout = manifests[0]["arms"]["A_real_synth"]["task_counts"]["layout"]
    return ('<details id="pilot-training-data"><summary>三组训练配方各包含哪些数据？布局框怎么用？</summary>'
            '<p>每组的方案都是从同一原模型微调一次。下表列出配方中的有效样本数，未计为凑齐批次而重复的记录。'
            '三组共用同一批合成整页；同一页也能用来教模型找布局、读裁块，所以样本数可以大于原图页数。</p>'
            + table(["训练样本", "A：真实＋整页", "B：仅整页", "C：整页＋布局和裁块"], data, num_cols=(1, 2, 3))
            + '<p>A 的真实数据分为文字、公式、表格、布局和整页 Markdown，过滤前各有 100 万条。'
            f'过滤后仍有 {real_layout:,} 条真实布局样本。C 用合成页成像退化后的元素类别和位置学习整页布局，'
            '也按这些标注框裁出文字、公式、表格用于识别训练。每组用同一份最终权重比较两种预测方式：'
            '一阶段看整页直接写 Markdown；两阶段先预测布局，再识别裁块并按顺序拼页。评测不使用标注框。</p></details>')
