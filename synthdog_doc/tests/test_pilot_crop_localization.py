"""Localization must compare the crops actually submitted and count each object once."""
import importlib.util
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/pilot_crop_localization.py'
spec = importlib.util.spec_from_file_location('crop_recall_diagnostic', SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_threshold_matching_is_one_to_one_and_maximizes_valid_pairs():
    assert m.matches(np.array([[1., .51], [.52, .49]]), .5) == 2
    assert m.matches(np.array([[.50], [.94]]), .5) == 1
    assert m.matches(np.array([[.5]]), .5) == 1
    assert m.matches(m.iou([[0, 0, 5, 5]], []), .5) == 0


def test_missing_ignored_and_offpage_targets_stay_out_of_denominator():
    def block(left, right, typ='text_block', ignore=False):
        return dict(poly=[left, 0, right, 0, right, 9, left, 9], category_type=typ, ignore=ignore)
    page = dict(page_info=dict(width=10, height=10), layout_dets=[
        block(-3, 4), block(1, 7, ignore=True), block(20, 23), block(1, 7, typ='figure')])
    totals = Counter()
    result = m.targets(page, (10, 10), totals)
    assert result == {'text': [[0, 0, 4, 9]], 'formula': [], 'table': []}
    assert totals == {'eligible:text_block': 1, 'ignored:text_block': 1, 'partly_clipped:text_block': 1,
                      'no_visible_area:text_block': 1}
    with pytest.raises(ValueError, match='dimensions'):
        m.targets(page, (100, 100), Counter())


def test_saved_crop_identity_includes_task_index_and_sort_order():
    marker = {'bbox': [0.1, 0.2, 0.3, 0.4]}
    parser = SimpleNamespace(parse_layout=lambda _: [marker])
    cutter = SimpleNamespace(plan_blocks=lambda _: [(7, 'image', 'skip:type', marker),
                                                      (7, 'table', 'table', marker)],
                             _crop_box=lambda *_: (2, 5, 13, 16))
    result = m.replay('page', '', (50, 50), {'page#1#table': 7}, parser, cutter, 4)
    assert result == {'text': [], 'formula': [], 'table': [(2, 5, 13, 16)]}
    for wrong in ({'page#0#table': 7}, {'page#1#text': 7}, {'page#1#table': 8}, {}):
        with pytest.raises(ValueError, match='replayed crop'):
            m.replay('page', '', (50, 50), wrong, parser, cutter, 4)
