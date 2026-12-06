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
REAL_TASK_LABELS = {"text": "文字", "formula": "公式", "table": "表格",
                    "layout": "布局", "markdown": "整页 Markdown"}
CROP_REPORT = "page_layout_coverage_20261204_v1/result.json"
CROP_SHA = "6accd9f42f370ad14f831d7ddf6d139224aceccdb9e257e2d347746602ad17ad"

RAW_LAYOUT_REPORT = "raw_layout_population_20261204_v2/result.json"
RAW_LAYOUT_SHA = "a87757043e1371ee48bc48c73a00d74ff040347cbd961d26a11217d358442bf7"
ELEMENT_BUILDER = "6b1e67311854820153924bd0c24120c627cb7c74ad689cf2d7c8a18db5138893"
COMMON_SCREEN_REPORT = "common_page_screen_20261204_retry1/result.json"
COMMON_SCREEN_SHA = "d21948818b2aff5d22886fdc6762feb90616b418b24f7c419d30f90221826f39"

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


def real_task_screening(recipe):
    """Compare the real source audit with the actual unpadded A manifest."""
    audited = {task: {} for task in REAL_TASK_LABELS}
    for source, task, status, n in recipe["source_status_counts"]:
        if source != "real":
            continue
        if task not in audited or status in audited[task] or type(n) is not int or n < 0:
            raise ValueError("invalid real task audit")
        audited[task][status] = n
    arm = recipe["arms"]["A_real_synth"]
    pages = recipe["common_synthetic_pages"]
    rows = []
    for task, label in REAL_TASK_LABELS.items():
        # A's Markdown count includes its synthetic pages. Its other tasks are all real.
        kept = arm["task_counts"][task] - (pages if task == "markdown" else 0)
        raw = sum(audited[task].values())
        if kept < 0 or kept != audited[task].get("ok"):
            raise ValueError("real source audit differs from the final A recipe: " + task)
        rows.append((label, raw, raw - kept, kept))
    totals = tuple(map(sum, zip(*(row[1:] for row in rows))))
    if totals[2] + pages != arm["unique_rows"]:
        raise ValueError("real counts and shared pages do not match A")
    return [*rows, ("五任务合计", *totals)]


def crop_coverage_note(root, recipe):
    """The optional page counts must come from the same plan as the published training rows."""
    path = root / CROP_REPORT
    if not path.is_file():
        return ""
    try:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != CROP_SHA:
            raise ValueError("different crop-coverage report")
        evidence = json.loads(data)
        pages = recipe["common_synthetic_pages"]
        counts = evidence["final_C_unique_rows_by_task"]
        if (evidence["training_plan_sha256"] != recipe["database_sha256"]
                or counts != recipe["arms"]["C_synth_elements"]["task_counts"]
                or pages != evidence["common_training_pages"]):
            raise ValueError("different training input")
        with_crop = evidence["pages_with_any_final_crop"]
        no_crop = evidence["pages_without_final_crop"]
        parents = evidence["pages_with_a_crop_by_type"]
        before = evidence["pages_with_both_image_matched_markdown_and_layout"]
        return (f'<p id="pilot-crop-coverage">初筛后的 {before:,} 张合成页逐页都有与整页图像对应的布局标注。'
                f'最终训练共用 {pages:,} 张，其中 {with_crop:,} 张为 C 组提供了至少一个识别裁块；'
                f'另有 {no_crop:,} 张保留整页和布局，没有识别裁块进入配方。'
                f'按来源页计，文字裁块来自 {parents["text"]:,} 页、公式来自 {parents["formula"]:,} 页、'
                f'表格来自 {parents["table"]:,} 页，同一页可贡献多类。这里核对了页与标注的对应关系，'
                '未逐框人工验收。</p>')
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"Skipping unverified crop coverage: {exc}", file=sys.stderr)
        return ""


def common_filter_note(root, recipe):
    path = root / COMMON_SCREEN_REPORT
    if not path.is_file():
        return ""
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != COMMON_SCREEN_SHA:
            raise ValueError("unverified common-page audit")
        j = json.loads(raw)
        n = j["not_in_common"]
        fail = "answer_exceeds_8192"
        cells = {(r["markdown"], r["layout"]): r["pages"] for r in j["excluded_pairs"]}
        if (j["inputs"]["plan"] != recipe["database_sha256"]
                or j["common_pages_each_arm"] != recipe["common_synthetic_pages"]
                or j["eligible_after_first_screen"] != n + j["common_pages_each_arm"]
                or j["output_token_limit"] != 8192 or j["excluded_by_document_type"] != {"newspaper": n}
                or len(cells) != len(j["excluded_pairs"]) or sum(cells.values()) != n
                or set(cells) != {(fail, "ready"), ("ready", fail), (fail, fail)}):
            raise ValueError("page audit differs from the frozen recipe")
        md, layout, both = cells[fail, "ready"], cells["ready", fail], cells[fail, fail]
        return (f'<p id="pilot-common-page-screen">初筛后未进入共同配方的 {n:,} 张都是报纸页。'
                f'按每条训练答案 {j["output_token_limit"]:,} token 的上限逐页核对：'
                f'{md:,} 张只有整页 Markdown 超限，{layout:,} 张只有布局 JSON 超限，{both:,} 张两种答案均超限。'
                f'其中 {layout:,} 张的整页 Markdown 本身通过筛选；为了让三组使用同一批页，'
                '只训练整页的 B 组也没有收录它们。这些页有布局标注，超限指答案长度。</p>')
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"Skipping unverified common-page audit: {exc}", file=sys.stderr)
        return ""



def raw_layout_note(root, recipe):
    """Distinguish an available detection target from an eligible OCR crop and an actual training row."""
    path = root / RAW_LAYOUT_REPORT
    if not path.is_file():
        return ""
    try:
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != RAW_LAYOUT_SHA:
            raise ValueError("different source census")
        result = json.loads(raw)
        pins = result["input_sha256"]
        if (result["element_builder_version"] != "sdd-elements-v2" or pins["element_derivation"] != ELEMENT_BUILDER
                or pins["prior"] != CROP_SHA or pins["plan"] != recipe["database_sha256"]):
            raise ValueError("not the training plan or its actual layout builder")
        total, kept = result["raw_input_pages"], result["eligible_with_verified_layout"]
        removed = result["early_excluded_by_reason"]
        if (sum(group["pages"] for group in removed.values()) + kept != total or
                any(not (g["pages"] == g["decoded_images"] == g["nonempty_layout_list"]
                         == g["annotation_matches_image_name_and_dimensions"] == g["has_usable_layout_target"])
                    for g in removed.values()) or removed["empty_target"]["with_any_recognition_crop"] != 0):
            raise ValueError("full source coverage not established")
        note = (f'<p id="pilot-raw-layout">筛选前的 {total:,} 张候选页全部有非空布局标注，按训练时的规则均可生成整页布局目标。'
                f'其中 {removed["empty_target"]["pages"]:,} 张的 Markdown 为空：它们有布局框，'
                '但没有可配文字、公式或表格答案的识别裁块。这些页未进入训练。</p>')
        common = recipe["common_synthetic_pages"]
        if set(removed) == {"known_real_overlap", "eval_name_overlap", "empty_target"} and 0 < common <= kept:
            note += (f'<p id="pilot-input-filters">合成整页初筛时，{removed["eval_name_overlap"]["pages"]:,} 张与评测清单里的页同名（仅按页名判断），'
                     f'{removed["known_real_overlap"]["pages"]:,} 张在已知命中真实评测文本片段的页名名单中，'
                     f'{removed["empty_target"]["pages"]:,} 张没有 Markdown；按首个命中原因各计一次。'
                     f'余下 {kept:,} 张中，{kept - common:,} 张未进入三组共同配方，最终每组配方收录相同的 {common:,} 张。'
                     '合成评测与训练仍共享部分模板和内容来源，分数反映同类合成文档上的效果。</p>')
        return note
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"Skipping unverified raw layouts: {exc}", file=sys.stderr)
        return ""


def pilot_recipe_table(root, table):
    try:
        manifests = []
        for name, digest in FROZEN.items():
            raw = (root / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"unexpected frozen recipe: {name}")
            manifests.append(json.loads(raw))
        rows = composition(*manifests)
        real_rows = real_task_screening(manifests[0])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Skipping pilot recipe counts: {exc}", file=sys.stderr)
        return ""
    data = [[name, *(f"{n:,}" for n in counts)] for name, *counts in rows]
    real_layout = manifests[0]["arms"]["A_real_synth"]["task_counts"]["layout"]
    actual = ('<p><a href="pilot-progress/training-inputs.html">已完训组实际读了哪些数据？按语言、文档类型和任务查看或下载</a></p>'
              if (root.parent / "portal/pilot-progress/training-inputs.html").is_file() else "")
    return ('<details id="pilot-training-data"><summary>三组训练配方各包含哪些数据？布局框怎么用？</summary>'
            '<p>每组的方案都是从同一原模型微调一次。下表列出配方中的有效样本数，未计为凑齐批次而重复的记录。'
            '三组共用同一批合成整页；同一页也能用来教模型找布局、读裁块，所以样本数可以大于原图页数。</p>'
            + table(["训练样本", "A：真实＋整页", "B：仅整页", "C：整页＋布局和裁块"], data, num_cols=(1, 2, 3))
            + '<section id="pilot-real-mixture"><h4>A 组原有的五项任务，分别留下了多少条？</h4>'
            + table(["真实数据任务", "过滤前（条）", "未进入 A（条）", "进入 A 配方（条）"],
                    [[label, *(f"{n:,}" for n in counts)] for label, *counts in real_rows], num_cols=(1, 2, 3))
            + '<p>这张表只计原有真实样本，不含新增合成整页或批次补齐；进入配方的条数不等于训练目前已读取的条数。</p></section>'
            + '<p>A 的真实数据分为文字、公式、表格、布局和整页 Markdown，过滤前各有 100 万条。'
            f'过滤后仍有 {real_layout:,} 条真实布局样本。C 用合成页成像退化后的元素类别和位置学习整页布局，'
            '也按这些标注框裁出文字、公式、表格用于识别训练。每组用同一份最终权重比较两种预测方式：'
            '一阶段看整页直接写 Markdown；两阶段先预测布局，再识别裁块并按顺序拼页。评测不使用标注框。</p>'
            + actual + raw_layout_note(root, manifests[1]) + common_filter_note(root, manifests[1])
            + crop_coverage_note(root, manifests[1]) + '</details>')
