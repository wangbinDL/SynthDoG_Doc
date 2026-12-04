import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pilot_recipe_table import FROZEN, composition, pilot_recipe_table  # noqa: E402
import pilot_recipe_table as recipe_table  # noqa: E402


def sample():
    def arm(counts):
        n = sum(counts.values())
        return {"task_counts": counts, "unique_rows": n, "training_rows": n + 3, "tail_repeats": 3}

    return {"status": "frozen", "database_sha256": "one-plan", "common_synthetic_pages": 2,
            "source_status_counts": [["real", task, "ok", 2] for task in recipe_table.TASKS],
            "arms": {"A_real_synth": arm(dict(text=2, formula=2, table=2, layout=2, markdown=4)),
                     "B_synth": arm(dict(markdown=2)),
                     "C_synth_elements": arm(dict(text=10, formula=3, table=4, layout=2, markdown=2))}}


def test_shared_pages_are_not_triple_counted_or_mistaken_for_training_instances():
    m = sample()
    rows = composition(m, m)
    assert rows[0][1:] == (10, 0, 0)
    assert rows[1][1:] == (2, 2, 2)
    assert rows[2][1:] == (0, 0, 2)
    assert rows[-1][1:] == (12, 2, 21)


def test_rejects_crossed_plans_or_incomplete_layouts():
    m = sample()
    other = dict(m, database_sha256="other-plan")
    with pytest.raises(ValueError, match="populations"):
        composition(other, m)
    wrong = copy.deepcopy(m)
    wrong["arms"]["C_synth_elements"]["task_counts"].update(layout=1, text=11)
    with pytest.raises(ValueError, match="layouts"):
        composition(m, wrong)


def test_real_breakdown_does_not_count_synthetic_markdown_padding_or_other_sources():
    m = sample()
    m["source_status_counts"] += [["real", "table", "eval_text_overlap", 1],
                                  ["real", "markdown", "answer_exceeds_8192", 3],
                                  ["synthetic", "markdown", "ok", 2], ["elements", "table", "ok", 4]]
    rows = {label: counts for label, *counts in recipe_table.real_task_screening(m)}
    assert rows["整页 Markdown"] == [5, 3, 2]
    assert rows["表格"] == [3, 1, 2]
    assert rows["五任务合计"] == [14, 4, 10]
    m["source_status_counts"].append(["real", "table", "ok", 2])
    with pytest.raises(ValueError, match="invalid real task audit"):
        recipe_table.real_task_screening(m)
    m["source_status_counts"].pop()
    m["arms"]["A_real_synth"]["task_counts"]["markdown"] += 1
    with pytest.raises(ValueError, match="final A recipe"):
        recipe_table.real_task_screening(m)


def test_changed_training_manifest_cannot_publish_invented_counts(tmp_path, monkeypatch):
    raw = json.dumps(sample()).encode()
    for filename in FROZEN:
        (tmp_path / filename).write_bytes(raw)
        monkeypatch.setitem(FROZEN, filename, hashlib.sha256(raw).hexdigest())
    def mk_table(*args, **kwargs):
        return "<table>fixture</table>"

    panel = pilot_recipe_table(tmp_path, mk_table)
    assert 'id="pilot-training-data"' in panel and '2 条真实布局样本' in panel
    (tmp_path / "recipes_frozen.json").write_bytes(raw + b" ")
    assert pilot_recipe_table(tmp_path, mk_table) == ""


def test_crop_coverage_needs_the_original_result_and_training_plan(tmp_path, monkeypatch):
    recipe = sample()
    ev = {"training_plan_sha256": "one-plan", "common_training_pages": 2,
          "pages_with_any_final_crop": 1, "pages_without_final_crop": 1,
          "pages_with_a_crop_by_type": {"text": 1, "formula": 1, "table": 1},
          "pages_with_both_image_matched_markdown_and_layout": 3,
          "final_C_unique_rows_by_task": recipe["arms"]["C_synth_elements"]["task_counts"]}
    path = tmp_path / recipe_table.CROP_REPORT
    path.parent.mkdir()
    data = json.dumps(ev).encode()
    path.write_bytes(data)
    monkeypatch.setattr(recipe_table, "CROP_SHA", hashlib.sha256(data).hexdigest())
    note = recipe_table.crop_coverage_note(tmp_path, recipe)
    assert "1 张为 C 组提供了至少一个识别裁块" in note and "另有 1 张保留整页和布局" in note
    assert recipe_table.crop_coverage_note(tmp_path, dict(recipe, database_sha256="other-plan")) == ""
    path.write_bytes(data.replace(b'"pages_without_final_crop": 1', b'"pages_without_final_crop": 0'))
    assert recipe_table.crop_coverage_note(tmp_path, recipe) == ""


def test_raw_layout_note_requires_the_extractor_used_for_training_and_every_excluded_page(tmp_path, monkeypatch):
    classification = {'pages': 3, 'decoded_images': 3, 'nonempty_layout_list': 3,
                      'annotation_matches_image_name_and_dimensions': 3, 'has_usable_layout_target': 3,
                      'with_any_recognition_crop': 0}
    evidence = {'raw_input_pages': 5, 'eligible_with_verified_layout': 2, 'early_excluded_by_reason': {'empty_target': classification},
                'element_builder_version': 'sdd-elements-v2', 'input_sha256': {
                    'element_derivation': recipe_table.ELEMENT_BUILDER, 'prior': recipe_table.CROP_SHA, 'plan': 'one-plan'}}
    p = tmp_path / recipe_table.RAW_LAYOUT_REPORT
    p.parent.mkdir()
    def show():
        data = json.dumps(evidence).encode()
        p.write_bytes(data)
        monkeypatch.setattr(recipe_table, 'RAW_LAYOUT_SHA', hashlib.sha256(data).hexdigest())
        return recipe_table.raw_layout_note(tmp_path, sample())
    assert '5 张候选页全部有非空布局标注' in show()
    assert 'pilot-input-filters' not in show()
    evidence['early_excluded_by_reason'].update(eval_name_overlap=classification.copy(),
                                               known_real_overlap=classification.copy())
    evidence.update(raw_input_pages=13, eligible_with_verified_layout=4)
    note = show()
    assert '按首个命中原因各计一次' in note and '4 张中，2 张未进入三组共同配方' in note
    classification['has_usable_layout_target'] = 2
    assert show() == ''
    classification['has_usable_layout_target'] = 3
    evidence['input_sha256']['element_derivation'] = 'earlier extraction code'
    assert show() == ''
