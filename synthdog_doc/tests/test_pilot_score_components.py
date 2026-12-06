import sys
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_portal_p2 import PILOT_STAGES, export_score, pilot_delta, table  # noqa: E402
from pilot_score_components import score_component_panel, terms  # noqa: E402


def test_terms_use_correctness_and_reconstruct_overall():
    row = dict(text_edit=0.25, formula_cdm=0.88, table_teds=0.8, overall=81)
    assert terms(row) == pytest.approx((75, 88, 80))
    with pytest.raises(ValueError, match="overall"):
        terms({**row, "overall": (25 + 88 + 80) / 3})


def test_same_setting_for_decomposition_and_measured_zero_distinct_from_pending():
    direct = PILOT_STAGES["one_stage"]

    def make(changed=False):
        records = []
        base = dict(
            status="verified",
            stage="one_stage",
            pages=1651,
            healthy=True,
            text_edit=0.25,
            formula_cdm=0.88,
            table_teds=0.8,
            overall=81,
            dataset_sha256="ds",
            gt_sha256="gt",
            setting_id="same",
            ruler_id="r",
            metric_page_counts={
                "text_edit": 1500,
                "formula_cdm": 300,
                "table_teds": 400,
            },
        )
        for label, mode, row in [
            ("原模型（未微调）", direct, base),
            (
                "A 组 · 配方",
                direct,
                {
                    **base,
                    "table_teds": 0.95,
                    "overall": 86,
                    "setting_id": "other" if changed else "same",
                },
            ),
            (
                "B 组",
                PILOT_STAGES["two_stage"],
                {
                    **base,
                    "text_edit": 1,
                    "formula_cdm": 0,
                    "table_teds": 0,
                    "overall": 0,
                },
            ),
            ("C 组", direct, None),
        ]:
            export_score(
                [], "试点", "Qwen3.5-4B", label, mode, "official1651", row, records
            )
        return BeautifulSoup(
            score_component_panel(
                records,
                {"official1651": ("原始 OmniDocBench", 1651)},
                direct,
                pilot_delta,
                table,
            ),
            "html.parser",
        )

    view = make()
    rows = [
        [c.get_text(strip=True) for c in r.select("td")]
        for r in view.select("tbody tr")
    ]
    assert rows[2][-4:] == ["0.00"] * 4 and rows[3][-4:] == ["—", "—", "—", "待测"]
    assert "80.00 到 95.00（+15.00），按三项等权折合综合分 +5.00" in view.get_text()
    assert "分差的拆解" not in make(changed=True).get_text()
