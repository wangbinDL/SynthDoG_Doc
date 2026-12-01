"""Retries preserve attempts without hiding missing or unexpected benchmark pages."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_benchmark_score_inputs import check_coverage  # noqa: E402


def test_attempts_with_dotted_page_names_preserve_full_coverage():
    rows = [{'record_id': 'PPT_11.2013_page_010.png', 'status': 'error'},
            {'record_id': 'PPT_11.2013_page_010.png', 'status': 'ok'},
            {'record_id': 'paper_page_001.jpg', 'status': 'refused'}]
    assert check_coverage(rows, {'PPT_11.2013_page_010', 'paper_page_001'}) == {
        'pages': 2, 'attempts': 3}


@pytest.mark.parametrize('rows', [[], [{'record_id': 'unknown.png'}], [{'status': 'error'}]])
def test_missing_or_wrong_page_identity_cannot_enter_full_set_scoring(rows):
    with pytest.raises(ValueError):
        check_coverage(rows, {'expected'})
