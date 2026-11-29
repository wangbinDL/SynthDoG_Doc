"""Verify parent-page isolation, transformed geometry and task contracts."""
import collections
import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_pilot_elements import bounds, crop_box, derive, choose_blocks  # noqa: E402


@pytest.mark.parametrize('poly', [
    [-1, 0, 10, 0, 10, 10, -1, 10],
    [0, 0, 110, 0, 110, 10, 0, 10],
    [0, 0, float('nan'), 0, 10, 10, 0, 10],
    [0, 0, 0, 0, 0, 0, 0, 0],
])
def test_invalid_target_geometry_cannot_be_clipped_into_valid_training(poly):
    with pytest.raises(ValueError):
        bounds(poly, 100, 100)


def test_only_padding_is_clipped():
    box = bounds([0, 1, 9.5, 1, 10, 10, 0, 10], 100, 100)
    assert crop_box(box, 100, 100) == [0, 0, 12, 12]


def test_derived_layout_is_full_page_and_crops_inherit_parent():
    img = io.BytesIO()
    Image.new('RGB', (100, 100), 'white').save(img, format='PNG')
    poly = [10, 10, 50, 10, 50, 30, 10, 30]
    block = {'category_type': 'text_block', 'poly': poly, 'text': 'hello', 'order': 3, 'anno_id': 'a'}
    row = {'width': 100, 'height': 100, 'image': img.getvalue(), 'odb': {'layout_dets': [block]}}
    outputs = list(derive(row, {'record_id': 'parent', 'source': '/source'}, collections.Counter()))
    layout, crop = outputs
    assert layout[0]['images'][0]['bytes'] == row['image']
    assert json.loads(layout[0]['messages'][1]['content']) == [
        {'type': 'text', 'bbox': [0.1, 0.1, 0.5, 0.3], 'angle': 0, 'order': 3}]
    assert crop[0]['record_id'] == 'parent:block-0000-text'
    assert crop[1]['page_uid'] == 'parent'
    assert crop[1]['crop_xyxy_exclusive'] == [8, 8, 52, 32]


def test_crop_cap_is_stable_and_keeps_special_text_roles():
    candidates = [{'task': 'text', 'index': i, 'block': {
        'category_type': kind, 'anno_id': str(i), 'order': i}}
        for i, kind in enumerate(['text_block'] * 20 + ['title', 'table_caption', 'page_footnote'])]
    selected = choose_blocks('page-a', candidates)
    assert len(selected) == 8
    assert selected == choose_blocks('page-a', candidates[::-1])
    assert {'title', 'table_caption', 'page_footnote'} <= {v['block']['category_type'] for v in selected}
