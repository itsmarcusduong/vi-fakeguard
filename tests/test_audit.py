import importlib.util
import sys
from pathlib import Path

import pytest

from vi_fakeguard import audit

ROOT = Path(__file__).parents[1]


def test_normalize_text_folds_case_punctuation_and_unicode_form():
    decomposed = "Không"  # o + combining circumflex
    assert audit.normalize_text(f"  {decomposed}  CÓ, gì! ") == "không có gì"
    assert audit.normalize_text(None) == ""


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://www.VnExpress.net/a-b.html?x=1#top", "vnexpress.net/a-b.html"),
        ("http://vnexpress.net/a-b.html/", "vnexpress.net/a-b.html"),
        ("vnexpress.net/a-b.html", "vnexpress.net/a-b.html"),
        ("  ", ""),
        (None, ""),
    ],
)
def test_normalize_url(url, expected):
    assert audit.normalize_url(url) == expected


def test_article_key_falls_back_to_context_hash():
    assert audit.article_key("https://x.vn/a", "text") == "x.vn/a"
    assert audit.article_key("", "Same text.") == audit.article_key(None, "same  TEXT")
    assert audit.article_key("", "a").startswith("ctx:")


def test_shared_keys_counts_keys_and_rows():
    out = audit.shared_keys({"train": ["a", "a", "b", "c"], "test": ["a", "d"], "dev": ["b"]})
    assert out["test|train"] == {"keys": 1, "rows_test": 1, "rows_train": 2}
    assert out["dev|train"] == {"keys": 1, "rows_dev": 1, "rows_train": 1}
    assert out["dev|test"] == {"keys": 0, "rows_dev": 0, "rows_test": 0}


def test_group_sizes():
    assert audit.group_sizes(["a"] * 6 + ["b"] * 6 + ["c"]) == {"1": 1, "6": 2}


def test_article_disjoint_drop_never_touches_test():
    keys = {"train": ["a", "b", "c", "a"], "dev": ["b", "e"], "test": ["a", "f"]}
    assert audit.article_disjoint_drop(keys) == {"test": [], "dev": [], "train": [0, 1, 3]}
    keys = {"train": ["e"], "dev": ["a", "e"], "test": ["a"]}
    assert audit.article_disjoint_drop(keys) == {"test": [], "dev": [0], "train": [0]}


def test_article_disjoint_drop_rejects_unknown_split():
    with pytest.raises(ValueError, match="unexpected split"):
        audit.article_disjoint_drop({"validation": ["a"]})


def test_exact_duplicates():
    out = audit.exact_duplicates({"train": ["A b.", "a B", "c"], "test": ["a b", "d"]})
    assert out["within_split_extra_rows"] == {"train": 1, "test": 0}
    assert out["between_splits"]["test|train"] == {"keys": 1, "rows_test": 1, "rows_train": 2}


def test_near_duplicate_counts():
    reference = ["giá xăng tăng mạnh trong tháng mười", "đội tuyển thắng ba không"]
    query = [
        "giá xăng tăng mạnh trong tháng mười",  # exact
        "giá xăng tăng mạnh trong tháng mười một",  # near
        "mưa lớn ở miền trung",  # unrelated
    ]
    out = audit.near_duplicate_counts(query, reference, [0.5, 0.99])
    assert out == {"0.50": 2, "0.99": 1}


def test_evidence_in_context():
    assert audit.evidence_in_context(["B c", "x"], ["a b c.", "y"]) == 0.5
    with pytest.raises(ValueError):
        audit.evidence_in_context([], [])


def test_label_cues():
    out = audit.label_cues(["a b", "a không c", "d"], [0, 1, 1])
    assert out == {
        "0": {"rows": 1, "mean_words": 2.0, "negation_share": 0.0},
        "1": {"rows": 2, "mean_words": 2.0, "negation_share": 0.5},
    }


@pytest.mark.parametrize(
    ("name", "canon"), [("validation", "dev"), ("Dev", "dev"), ("test", "test")]
)
def test_canonical_split(name, canon):
    assert audit.canonical_split(name) == canon


def test_canonical_split_rejects_unknown():
    with pytest.raises(ValueError):
        audit.canonical_split("extra")


def _run_audit():
    spec = importlib.util.spec_from_file_location("run_audit", ROOT / "scripts" / "run_audit.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["run_audit"] = module
    spec.loader.exec_module(module)
    return module


def _split(urls, contexts, labels, statements):
    n = len(labels)
    return {
        "Url": urls,
        "Context": contexts,
        "Evidence": [c.split(".")[0] for c in contexts],
        "labels": labels,
        "Statement": statements,
        "annotation_id": [f"id{i}" for i in range(n)],
    }


def test_analyse_on_synthetic_data():
    data = {
        "train": _split(
            ["https://a.vn/1", "https://a.vn/1", "https://a.vn/2", ""],
            ["Bài một. Tiếp.", "Bài một. Tiếp.", "Bài hai.", "Bài ba."],
            [0, 1, 2, 0],
            ["giá tăng", "giá không tăng", "trời mưa", "đội thắng"],
        ),
        "dev": _split(["https://a.vn/3"], ["Bài bốn."], [1], ["lúa được mùa"]),
        "test": _split(
            ["http://www.a.vn/1/", "https://b.vn/9"],
            ["Bài một. Tiếp.", "Bài ba."],
            [2, 0],
            ["giá tăng", "cầu mới"],
        ),
    }
    out = _run_audit().analyse(data)
    assert out["rows"] == {"train": 4, "dev": 1, "test": 2}
    assert out["missing_url"] == {"train": 1, "dev": 0, "test": 0}
    assert out["articles"] == {"train": 3, "dev": 1, "test": 2}
    assert out["shared_articles_by_url_or_context"]["test|train"]["keys"] == 1
    # "Bài ba." has a URL in test but none in train: only the context key finds the overlap.
    assert out["shared_articles_by_context_only"]["test|train"]["keys"] == 2
    assert out["exact_duplicate_statements"]["between_splits"]["test|train"]["keys"] == 1
    drop = out["article_disjoint_drop"]
    assert drop["rows"] == {"test": 0, "dev": 0, "train": 2}
    assert drop["ids_first_20"]["train"] == ["id0", "id1"]
    assert drop["exceeds_max_share"] is True
    assert out["evidence_in_context"]["train"] == 1.0
