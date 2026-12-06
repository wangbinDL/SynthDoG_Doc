"""A printable release must refuse a provisional sheet or a stale paired report."""

import base64
import csv
import io
import itertools
import sys
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pilot_final_page import PAGES, SPLITS, build  # noqa: E402


def comparison_fixture():
    buf = io.StringIO()
    csvw = csv.writer(buf)
    csvw.writerow(
        [
            "模型",
            "训练配方",
            "预测方式",
            "评测集",
            "评测集总页数",
            "状态",
            "综合分（0–100）",
            "评分回退或降级",
        ]
    )
    for i, (s, n) in itertools.product(range(8), zip(SPLITS, PAGES)):
        csvw.writerow([f"reference{i}", "参考模型", "整页", s, n, "已测", i, "否"])
    methods = [("一阶段", "整页直出"), ("两阶段", "预测布局后逐块识别")]
    modes = []
    differences = []
    for index, recipe in enumerate(("原模型", "A", "B", "C")):
        for tag, method in methods:
            for s, n in zip(SPLITS, PAGES):
                csvw.writerow(
                    [
                        "fixture",
                        recipe,
                        tag + " · " + method,
                        s,
                        n,
                        "已测",
                        index,
                        "是" if tag == "两阶段" else "否",
                    ]
                )
            cells = [recipe, method] + [
                f"{index:.2f}" + ("†" if tag == "两阶段" else "")
            ] * 3
            modes.append("| " + " | ".join(cells) + " |")

    def table(cols, body):
        return (
            "| "
            + " | ".join(cols)
            + " |\n|"
            + "---|" * len(cols)
            + "\n"
            + "\n".join(body)
            + "\n"
        )

    for (pair, delta), (_, method), s in itertools.product(
        [("A − B", -1), ("A − C", -2), ("C − B", 1)], methods, SPLITS
    ):
        differences.append(f"| {pair} | {method} | {s} | {delta:+.2f} | x | 3 | x |")
    md = (
        "# Fixture\n\n18/18\n\n"
        + table(["权重", "模式", *SPLITS], modes)
        + "\n"
        + table(list("ABCDEFG"), differences)
    )
    raw = base64.b64encode(buf.getvalue().encode()).decode()
    return (
        f'<a download="synthdog-doc-scores.csv" href="data:text/csv;base64,{raw}"></a>',
        md,
    )


def test_same_measured_zero_and_scorer_flag_survive_printable_export():
    board, md = comparison_fixture()
    html = BeautifulSoup(build(board, md), "html.parser")
    tables = html.select("table")
    assert [len(t.select("tbody tr")) for t in tables] == [8, 8, 18]
    assert [tr.select("td")[2].text for tr in tables[0].select("tbody tr")[:2]] == [
        "0.00",
        "0.00†",
    ]


@pytest.mark.parametrize(
    "old,new", [("18/18", "17/18"), ("0.00†", "0.00"), ("| -2.00 |", "| +2.00 |")]
)
def test_refuses_incomplete_report_missing_flag_and_wrong_difference(old, new):
    board, md = comparison_fixture()
    with pytest.raises(ValueError):
        build(board, md.replace(old, new, 1))


def test_measured_zero_cannot_be_replaced_with_a_missing_csv_score():
    board, md = comparison_fixture()
    anchor = BeautifulSoup(board, "html.parser").a
    header, encoded = anchor["href"].split(",", 1)
    raw = base64.b64decode(encoded)
    assert "已测,0,否".encode() in raw
    anchor["href"] = (
        header
        + ","
        + base64.b64encode(
            raw.replace("已测,0,否".encode(), "待测,,".encode(), 1)
        ).decode()
    )
    with pytest.raises(ValueError, match="incomplete"):
        build(str(anchor), md)


def test_reference_gaps_pick_each_datasets_leader_before_rounding():
    board, md = comparison_fixture()
    anchor = BeautifulSoup(board, "html.parser").a
    prefix, encoded = anchor["href"].split(",", 1)
    rows = list(csv.reader(io.StringIO(base64.b64decode(encoded).decode())))
    for row in rows[1:]:
        if row[1] != "参考模型":
            continue
        if row[3] == SPLITS[0] and row[0] in ("reference1", "reference2"):
            row[6] = "50.004" if row[0] == "reference2" else "50.001"
        if row[3] == SPLITS[1] and row[0] in ("reference4", "reference5"):
            row[6] = "31.25"
    rewritten = io.StringIO()
    csv.writer(rewritten).writerows(rows)
    anchor["href"] = (
        prefix + "," + base64.b64encode(rewritten.getvalue().encode()).decode()
    )
    gaps = [
        li.text
        for li in BeautifulSoup(build(str(anchor), md), "html.parser").select(
            "#reference-gaps li"
        )
    ]
    assert len(gaps) == 3
    assert (
        "reference2（50.00）" in gaps[0]
        and "reference1" not in gaps[0]
        and "-49.00" in gaps[0]
    )
    assert "reference4（31.25）、reference5（31.25）" in gaps[1] and "-30.25" in gaps[1]
    assert "reference7（7.00）" in gaps[2] and "-6.00" in gaps[2]
