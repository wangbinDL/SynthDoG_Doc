import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pilot_comparison_gallery import choose, snippet  # noqa: E402


def test_page_selection_uses_official_language_labels_and_is_independent_of_input_order():
    def page(name, language, kind, ignored=False):
        return {
            "page_info": {
                "image_path": name,
                "width": 100,
                "height": 70,
                "page_attribute": {"language": language},
            },
            "layout_dets": [
                {
                    "category_type": kind,
                    "ignore": ignored,
                    "text": "content available",
                    "poly": [-5, 10, 80, 10, 80, 80, -5, 80],
                }
            ],
        }

    pool = [
        page("book1.jpg", "simplified_chinese", "table"),
        page("book2.jpg", "traditional_chinese", "table"),
        page("hidden.jpg", "simplified_chinese", "table", True),
        page("formula.png", "english", "equation_isolated"),
        page("text.png", "english", "text_block"),
    ]
    rows = choose("official", pool)
    assert rows == choose("official", pool[::-1])
    assert rows[0][1] in ("book1.jpg", "book2.jpg")
    assert [r[1] for r in rows[1:]] == ["formula.png", "text.png"]
    assert all(r[-1][1] == [0, 10 / 70, 0.8, 1] for r in rows)


def test_late_table_excerpt_is_literal_and_empty_and_truncated_are_distinct():
    prefix = "较长的页首。" * 180
    table = "<table><tr><td>7</td></tr></table>"
    found = snippet(prefix + table, "table", "truncated")
    assert found["prefix"] == prefix[:700] and found["near"] == table
    assert found["length"] == len(prefix + table) and found["status"] == "truncated"
    assert snippet(" plain ", "formula", "saved")["near"] is None
    assert snippet("\n", "table", "empty") == {
        "status": "empty",
        "length": 0,
        "prefix": "",
        "near": None,
    }
