import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pilot_common_page_screen import LENGTH, explain  # noqa: E402
import pilot_recipe_table as display  # noqa: E402


def source():
    db = sqlite3.connect(":memory:")
    db.executescript("""
      CREATE TABLE records(id INTEGER PRIMARY KEY, record_id, family, element, parent_page, image_sha, status, target_tokens);
      CREATE TABLE candidates(id INTEGER PRIMARY KEY);
      CREATE TABLE common_pages(record_id PRIMARY KEY);
      CREATE TABLE selected(arm, rid, PRIMARY KEY(arm,rid));
    """)
    # Last page has two short targets but its layout failed a later selection rule.
    for i, (md_len, layout_len, candidate) in enumerate([(20, 8192, True), (9000, 20, True), (20, 9000, True),
                                                         (9000, 9000, True), (20, 21, False)]):
        page = f"sdd:test:newspaper__xx__1__{i}"
        for rid, name, group, task, n in [(i*2,page,"synthetic","markdown",md_len),
                                          (i*2+1,page+":layout","elements","layout",layout_len)]:
            db.execute("INSERT INTO records VALUES (?,?,?,?,?,?,?,?)",
                       (rid,name,group,task,page,f"{i:064x}","ok" if n <= 8192 else LENGTH,n))
            if n <= 8192 and (task == "markdown" or candidate):
                db.execute("INSERT INTO candidates VALUES (?)",(rid,))
        if i==0:
            db.execute("INSERT INTO common_pages VALUES (?)",(page,))
            db.executemany("INSERT INTO selected VALUES (?,?)",((arm, i*2) for arm in range(3)))
    audit = [["synthetic","markdown","ok",3],["synthetic","markdown",LENGTH,2],
             ["elements","layout","ok",3],["elements","layout",LENGTH,2]]
    mix = {"languages":["xx"],"document_types":["newspaper"],"source_pages":5,"unique_training_pages":1,
           "pages":{"xx":{"newspaper":1}},"excluded":{"xx":{"newspaper":4}}}
    return db, audit, mix


def test_excludes_each_page_once_and_observes_later_selection_separately():
    db, audit, mix = source()
    r = explain(db, audit, mix)
    assert (r["eligible_after_first_screen"],r["common_pages_each_arm"],r["not_in_common"]) == (5,1,4)
    assert {(v["markdown"],v["layout"]):v["pages"] for v in r["excluded_pairs"]} == {
        (LENGTH,"ready"):1, ("ready",LENGTH):1, (LENGTH,LENGTH):1, ("ready","ok_not_candidate"):1}
    assert r["excluded_by_document_type"] == {"newspaper":4}


@pytest.mark.parametrize(("sql","message"), [
    ("DELETE FROM selected WHERE arm=1", "actual recipe pages differ"),
    ("UPDATE records SET target_tokens=31 WHERE status='answer_exceeds_8192'", "length and audit reason"),
    ("DELETE FROM records WHERE id=5", "image-mismatched"),
    ("UPDATE records SET image_sha='x' WHERE id=4", "image-mismatched")])
def test_refuses_missing_layout_bad_token_evidence_or_a_recipe_with_different_pages(sql, message):
    db, audit, mix = source()
    db.execute(sql)
    with pytest.raises(ValueError, match=message):
        explain(db, audit, mix)


def test_published_audit_is_bound_to_the_matching_recipe(tmp_path):
    import json
    path = tmp_path/display.COMMON_SCREEN_REPORT
    path.parent.mkdir()
    data = (Path(__file__).resolve().parents[1]/"docs/pilot_common_page_screen_20261204.json").read_bytes()
    path.write_bytes(data)
    evidence = json.loads(data)
    recipe = {"database_sha256":evidence["inputs"]["plan"],"common_synthetic_pages":evidence["common_pages_each_arm"]}
    assert '只训练整页的 B 组也没有收录' in display.common_filter_note(tmp_path, recipe)
    assert not display.common_filter_note(tmp_path, dict(recipe, database_sha256="different-plan"))
    path.write_bytes(data.replace(b"638",b"639",1))
    assert not display.common_filter_note(tmp_path, recipe)
