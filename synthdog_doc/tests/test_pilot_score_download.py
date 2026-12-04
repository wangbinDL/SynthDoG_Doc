"""Reading the CSV in a spreadsheet must preserve measured zeroes and trial blanks."""
import base64
import csv
import io
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_portal_p2 import export_score, pilot_comparison_table, score_download  # noqa: E402


def test_download_separates_reference_and_partial_trial_results():
    rows = []
    export_score(rows, '参考榜 · 英文整页 8K', 'Qwen3.5-4B', '参考模型', '整页 → Markdown',
                 'official1651', {'overall': 85.5896, 'pages': 1651, 'healthy': True})
    values = {'real1883': {'stage': 'one_stage', 'status': 'scoring', 'overall': 99, 'pages': 1883},
              'official1651': {'stage': 'one_stage', 'status': 'verified', 'overall': 0.0,
                               'pages': 1651, 'healthy': False}}
    pilot_comparison_table({'baselines': {'one_stage': {'results': values}}, 'runs': []}, rows)
    tag = ET.fromstring(score_download(rows)).find('a')
    assert tag.get('download') == 'synthdog-doc-scores.csv'
    raw = base64.b64decode(tag.get('href').split(',', 1)[1], validate=True)
    assert raw.startswith(b'\xef\xbb\xbf')
    data = list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
    assert len(data) == 7
    assert data[0]['对照口径'] != data[1]['对照口径'] and data[0]['综合分（0–100）'] == '85.5896'
    assert (data[1]['综合分（0–100）'], data[1]['状态'], data[1]['评分回退或降级']) == ('0.0', '已测', '是')
    assert data[3]['评测集'] == '多语言真实' and data[3]['评测集总页数'] == '1883'
    assert (data[3]['综合分（0–100）'], data[3]['状态'], data[3]['评分回退或降级']) == ('', '待测', '')


@pytest.mark.parametrize('value,pages', [(False, 1651), (90, 1649), (float('nan'), 1651), (101, 1651),
                                         (None, 1651)])
def test_invalid_measurement_cannot_be_downloaded_as_a_full_result(value, pages):
    with pytest.raises(ValueError):
        export_score([], '试点', 'Qwen3.5-4B', 'B', '直出', 'official1651',
                     {'overall': value, 'pages': pages, 'status': 'verified'})
