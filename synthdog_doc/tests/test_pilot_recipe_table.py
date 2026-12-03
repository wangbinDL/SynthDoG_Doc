import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pilot_recipe_table import FROZEN, composition, pilot_recipe_table  # noqa: E402


def sample():
    def arm(counts):
        n = sum(counts.values())
        return {"task_counts": counts, "unique_rows": n, "training_rows": n + 3, "tail_repeats": 3}

    return {"status": "frozen", "database_sha256": "one-plan", "common_synthetic_pages": 2,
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
