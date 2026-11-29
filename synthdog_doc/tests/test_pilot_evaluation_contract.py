"""Protect population identity, invalid layout handling, and full-page failures."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from freeze_pilot_eval import make_canary, population_rows  # noqa: E402
from pilot_twostage import complete_objects, parse_layout, validate_blocks  # noqa: E402
from run_pilot_eval import (  # noqa: E402
    assert_coverage, atomic_json, observed_setting_matches, prediction_row, write_frozen_jsonl,
)


def source(tmp_path, names):
    gt = tmp_path / 'gt.json'
    gt.write_text(json.dumps([{'page_info': {'image_path': name}} for name in names]))
    for name in names:
        (tmp_path / name).touch()
    return {'name': 'source', 'gt': str(gt), 'images': str(tmp_path), 'pages': len(names)}


def test_dotted_page_ids_survive_without_collisions(tmp_path):
    _, rows = population_rows('test', [source(tmp_path, ['article.v1.png', 'article.v2.jpg'])])
    assert [row['page_id'] for row in rows] == ['article.v1', 'article.v2']
    assert len({row['record_id'] for row in rows}) == 2


def test_scorer_extension_collision_fails(tmp_path):
    with pytest.raises(ValueError, match='duplicate scorer identity'):
        population_rows('test', [source(tmp_path, ['article.jpg', 'article.png'])])


def test_missing_page_cannot_silently_shrink_evaluation(tmp_path):
    spec = source(tmp_path, ['article.jpg'])
    (tmp_path / 'article.jpg').unlink()
    with pytest.raises(ValueError, match='missing evaluation image'):
        population_rows('test', [spec])


def test_language_fallback_is_copied_to_versioned_delivery(tmp_path):
    name = 'book__ar__source__p003.jpg'
    gt = tmp_path / 'gt.json'
    gt.write_text(json.dumps([{'page_info': {'image_path': name}}]))
    fallback = tmp_path / 'fallback' / 'ar'
    fallback.mkdir(parents=True)
    (fallback / name).write_bytes(b'encoded image fixture')
    _, rows = population_rows('real', [{'name': 'mixed_sources', 'gt': str(gt), 'pages': 1,
        'images': str(tmp_path / 'absent'), 'fallback_images': [str(fallback.parent)],
        'delivery_images': str(tmp_path / 'delivery')}])
    image = Path(rows[0]['image'])
    assert image.is_absolute() and image.read_bytes() == (fallback / name).read_bytes()
    assert rows[0]['source_image'] == str((fallback / name).resolve())


def test_staged_canary_points_to_final_ground_truth_location(tmp_path):
    staging = tmp_path / 'staging'
    (staging / 'gt').mkdir(parents=True)
    names = [f'page-{i}.jpg' for i in range(16)]
    (staging / 'gt' / 'real.json').write_text(json.dumps([
        {'page_info': {'image_path': name}} for name in names]))
    report = {'datasets': {'real': {'pages': 16}}, 'status': 'frozen'}
    (staging / 'MANIFEST.json').write_text(json.dumps(report))
    rows = [{'dataset': 'real', 'name': name, 'image_sha256': name} for name in names]
    make_canary(staging, report, rows, final_folder=tmp_path / 'published')
    manifest = json.loads((staging / 'canary' / 'MANIFEST.json').read_text())
    assert manifest['total_pages'] == 8 and manifest['diagnostic']
    assert manifest['datasets']['real']['gt'] == str(tmp_path / 'published/canary/gt/real.json')
    assert len(json.loads((staging / 'canary/gt/real.json').read_text())) == 8


def test_interrupted_atomic_publication_preserves_previous_manifest(tmp_path, monkeypatch):
    path = tmp_path / 'RUN.json'
    atomic_json(path, {'complete': 'old'})

    def interrupted(source, target):
        raise OSError('interrupted before publication')

    monkeypatch.setattr(Path, 'replace', interrupted)
    with pytest.raises(OSError):
        atomic_json(path, {'complete': 'new'})
    assert json.loads(path.read_text()) == {'complete': 'old'}


@pytest.mark.parametrize('rows', [[], [{'record_id': 'a'}, {'record_id': 'a'}],
                                 [{'record_id': 'a'}, {'record_id': 'c'}]])
def test_prediction_count_does_not_replace_population_identity(rows):
    with pytest.raises(ValueError, match='population mismatch'):
        assert_coverage(rows, ['a', 'b'])


def test_layout_guard_keeps_index_and_repeated_reading_order():
    blocks = [{'bbox': [0, 0, 1, 1], 'order': 0, 'type': 'text'},
              {'bbox': [0, float('nan'), 1, 1], 'order': 0, 'type': 'text'},
              {'bbox': [0, 0, 0.5, 0.5], 'order': 0, 'type': 'table'}]
    normalized = validate_blocks(blocks)
    assert len(normalized) == 3
    assert [block['order'] for block in normalized] == [0, 0, 0]
    assert normalized[1]['bbox'] == []
    assert normalized[2]['type'] == 'table'


def test_infinite_order_and_malformed_box_do_not_crash_batch():
    assert validate_blocks([{'bbox': None, 'order': float('inf')}]) == [{'bbox': [], 'order': 0}]


def test_native_qwen_coordinates_and_chinese_types_are_not_empty_layouts():
    blocks = parse_layout('```json\n[{"bbox_2d":[113,67,458,192],"label":"表格"},'
                          '{"bbox_2d":[0,0,1000,1000],"label":"图片"}]\n```')
    assert blocks[0]['bbox'] == [0.113, 0.067, 0.458, 0.192]
    assert [block['type'] for block in blocks] == ['table', 'image']


def test_training_schema_and_repeated_order_keep_their_meaning():
    blocks = [{'type': 'text', 'bbox': [0, 0, 0.5, 1], 'order': 0, 'angle': 0},
              {'type': 'equation', 'bbox': [0.5, 0, 1, 1], 'order': 0}]
    assert parse_layout(json.dumps(blocks)) == blocks


def test_native_truncated_prefix_ignores_unfinished_object_and_quoted_braces():
    first = {'bbox_2d': [0, 0, 500, 500], 'text_content': 'a } " {'}
    blocks = parse_layout('[' + json.dumps(first) + ', {"bbox_2d":[')
    assert len(blocks) == 1 and blocks[0]['type'] == 'text'
    assert blocks[0]['bbox'] == [0, 0, 0.5, 0.5]


@pytest.mark.parametrize('box', [[-1, 0, 900, 900], [0, 0, 1001, 900],
                                [0, 0, 0, 900], [0, 0, float('inf'), 900], None])
def test_invalid_native_coordinates_are_never_guessed_or_clipped(box):
    assert parse_layout(json.dumps([{'bbox_2d': box, 'label': 'text'}]))[0]['bbox'] == []


def test_dual_coordinate_fields_are_invalid_and_unknown_labels_stay_unknown():
    blocks = parse_layout('[{"bbox":[0,0,1,1],"bbox_2d":[0,0,1000,1000],"label":"helmet"}]')
    assert blocks[0]['bbox'] == [] and blocks[0]['type'] == 'helmet'
    assert complete_objects('unstructured prose') == []


def test_text_content_is_only_a_type_hint_not_recognition_output():
    block = parse_layout('[{"bbox_2d":[0,0,1000,1000],"text_content":"not OCR output"}]')[0]
    assert block['type'] == 'text' and 'response' not in block


def test_empty_and_truncated_outputs_remain_in_population():
    page = {'name': 'a.jpg', 'page_id': 'a', 'record_id': 'real-00000.jpg'}
    empty = prediction_row(page, {'response': ''}, False)
    partial = prediction_row(page, {'response': 'partial'}, True)
    assert empty['status'] == 'empty' and empty['record_id'] == 'a.jpg'
    assert partial['status'] == 'truncated' and partial['pred_markdown'] == 'partial'


def test_resume_cannot_change_inputs(tmp_path):
    path = tmp_path / 'inputs.jsonl'
    write_frozen_jsonl(path, [{'record_id': 'a'}])
    with pytest.raises(ValueError, match='frozen input changed'):
        write_frozen_jsonl(path, [{'record_id': 'b'}])


def test_thinking_serialization_is_normalized_without_accepting_unknown():
    assert observed_setting_matches('enable_thinking', 'false', False)
    assert not observed_setting_matches('enable_thinking', None, False)
    assert not observed_setting_matches('max_new_tokens', 8192, 16384)
