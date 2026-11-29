"""Element counts must not change the weight of each evaluation page."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from verify_benchmark_scores import per_page  # noqa: E402


def test_multiple_formulas_are_averaged_within_each_page_first():
    scores = {'article.v1.png_[1]': 0.0, 'article.v1.png_[2]': 1.0,
              'article.v2.jpg_[3]': 1.0}
    assert per_page(scores) == {'article.v1.png': 0.5, 'article.v2.jpg': 1.0}


def test_table_metric_selects_teds_without_losing_dotted_names():
    assert per_page({'a.b.jpg_[0]': {'TEDS': 0.5, 'TEDS_structure_only': 1.0}}, 'TEDS') == {'a.b.jpg': 0.5}


@pytest.mark.parametrize('scores', [{'unrecognized': 1.0}, {'a.jpg_[0]': float('nan')}])
def test_bad_identity_or_nonfinite_score_cannot_be_published(scores):
    with pytest.raises(ValueError):
        per_page(scores)
