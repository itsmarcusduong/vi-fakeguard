import pytest

from vi_fakeguard.retrieval import fit_vectorizer, retrieve, split_sentences, token_recall

ARTICLE = (
    "Giá xăng tăng 500 đồng từ chiều nay. Bộ Công Thương cho biết giá dầu thế giới tăng. "
    "Trận đấu tối qua kết thúc với tỉ số 2-1! 3 cầu thủ bị thẻ vàng."
)


def test_split_sentences():
    assert split_sentences(ARTICLE) == [
        "Giá xăng tăng 500 đồng từ chiều nay.",
        "Bộ Công Thương cho biết giá dầu thế giới tăng.",
        "Trận đấu tối qua kết thúc với tỉ số 2-1!",
        "3 cầu thủ bị thẻ vàng.",
    ]
    assert split_sentences("") == []
    assert split_sentences("TP.HCM có mưa. ông A.B nói") == ["TP.HCM có mưa.", "ông A.B nói"]


@pytest.fixture(scope="module")
def vectorizer():
    return fit_vectorizer([ARTICLE, ARTICLE])


def test_retrieve_picks_similar_sentences_in_article_order(vectorizer):
    out = retrieve(vectorizer, "giá dầu thế giới và giá xăng tăng", ARTICLE, k=2)
    assert (
        out == "Giá xăng tăng 500 đồng từ chiều nay. Bộ Công Thương cho biết giá dầu thế giới tăng."
    )
    assert retrieve(vectorizer, "tỉ số trận đấu", ARTICLE, k=1) == (
        "Trận đấu tối qua kết thúc với tỉ số 2-1!"
    )


def test_retrieve_edge_cases(vectorizer):
    assert retrieve(vectorizer, "x", "", k=2) == ""
    assert retrieve(vectorizer, "không liên quan", "Câu một. Câu hai.", k=1) == "Câu một."
    with pytest.raises(ValueError):
        retrieve(vectorizer, "x", ARTICLE, k=0)


def test_token_recall():
    assert token_recall("giá xăng tăng", "Giá xăng giảm") == pytest.approx(2 / 3)
    assert token_recall("", "abc") == 0.0


def _load_runner():
    import importlib.util
    import sys
    from pathlib import Path

    root = Path(__file__).parents[1]
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "run_evidence", root / "scripts" / "run_evidence.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_add_retrieved_and_pairs():
    run = _load_runner()
    part = {
        "Statement": ["giá xăng tăng 500 đồng"],
        "Evidence": ["Giá xăng tăng 500 đồng từ chiều nay."],
        "Context": [ARTICLE],
    }
    split = {"train": dict(part, Context=[ARTICLE, ARTICLE]), "dev": dict(part)}
    split["train"]["Statement"] = part["Statement"] * 2
    split["train"]["Evidence"] = part["Evidence"] * 2
    stats = run.add_retrieved(split, k=1)
    assert split["dev"]["Retrieved"] == ["Giá xăng tăng 500 đồng từ chiều nay."]
    assert (
        stats["dev"]["mean_gold_token_recall"] == 1.0 and stats["dev"]["share_full_recall"] == 1.0
    )
    assert run.pairs("Retrieved")(split["dev"]) == [
        ("giá xăng tăng 500 đồng", "Giá xăng tăng 500 đồng từ chiều nay.")
    ]


def test_evidence_gate_requires_identical_dev_predictions():
    run = _load_runner()
    reference = {"seeds": {"13": {"predictions": {"dev": [0, 1, 2]}, "dev": {"macro_f1": 0.5}}}}
    ok = {"predictions": {"dev": [0, 1, 2]}, "dev": {"macro_f1": 0.5}}
    bad = {"predictions": {"dev": [0, 1, 1]}, "dev": {"macro_f1": 0.4}}
    assert run.check_gate(reference, ok)["passed"] is True
    assert run.check_gate(reference, bad)["passed"] is False
