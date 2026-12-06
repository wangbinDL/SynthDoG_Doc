import csv
import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pilot_training_exposure_report import KINDS, LANGS, TASKS, render  # noqa: E402


def group(name):
    def cell(src, task, lang, kind):
        return dict(
            source=src,
            task=task,
            language=lang,
            document_type=kind,
            unpadded_examples=2,
            padding_reads=0,
            reads=2,
            supervised_tokens=8,
        )

    rows = [cell("synthetic", "markdown", lang, k) for lang in LANGS for k in KINDS]
    n = 2 * len(rows)
    if name == "C_synth_elements":
        rows += [cell("elements", "layout", lang, k) for lang in LANGS for k in KINDS]
        rows += [
            cell("elements", t, "ar", "book") for t in ("formula", "table", "text")
        ]
    if name == "A_real_synth":
        rows += [cell("real", t, None, None) for t in TASKS]
    padding = (-2 * len(rows)) % 256
    rows[-1].update(
        padding_reads=padding, reads=2 + padding, supervised_tokens=4 * (2 + padding)
    )
    total = 2 * len(rows) + padding
    return dict(
        arm=name,
        plan_sha256="plan",
        mix_sha256="provenance",
        cells=rows,
        total_reads=total,
        steps=total // 256,
        all_supervised_tokens=total * 4,
        distinct_synthetic_full_pages=n,
    )


def test_only_finished_arms_have_rows_and_absent_completed_cells_are_zero():
    b, c = group("B_synth"), group("C_synth_elements")
    name, raw, html, _ = render([b, c])
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    assert name == "training-inputs-bc.csv" and len(rows) == 1080
    assert {r["组"] for r in rows} == {
        "B",
        "C",
    } and "A 的最终用量待训练验收" in html.decode()
    bn_formula = [
        r
        for r in rows
        if (r["组"], r["语言代码"], r["类型代码"], r["训练任务"])
        == ("C", "bn", "book", "公式裁块")
    ]
    assert (
        len(bn_formula) == 1
        and bn_formula[0]["实际读取"] == bn_formula[0]["监督输出token"] == "0"
    )
    name, raw, _, _ = render([group("A_real_synth"), b, c])
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    real = [r for r in rows if r["来源"] == "真实"]
    assert name == "training-inputs-abc.csv" and len(rows) == 1265 and len(real) == 5
    assert all(r["组"] == "A" and r["语言代码"] == r["类型代码"] == "" for r in real)


def test_equal_size_different_language_distribution_cannot_be_pooled():
    b, c = group("B_synth"), group("C_synth_elements")
    for delta, v in zip([1, -1], c["cells"][:2]):
        v["unpadded_examples"] += delta
        v["reads"] += delta
        v["supervised_tokens"] += 4 * delta
    with pytest.raises(ValueError, match="populations differ"):
        render([b, c])
