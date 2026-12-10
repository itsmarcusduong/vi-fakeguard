import importlib.util
import sys
from pathlib import Path

import pytest

from vi_fakeguard.baselines import majority_label, tfidf_logreg

ROOT = Path(__file__).parents[1]


def _load(name):
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_majority_label_breaks_ties_by_smallest_label():
    assert majority_label([2, 2, 1, 1, 0]) == 1
    assert majority_label([2, 2, 2, 0]) == 2


CLAIMS = [
    "giá xăng tăng",
    "giá xăng không tăng",
    "mưa ở hà nội",
    "giá vàng tăng",
    "giá vàng không tăng",
]
LABELS = [0, 1, 2, 0, 1]


def test_tfidf_learns_a_separable_toy_task():
    claims = CLAIMS * 4
    labels = LABELS * 4
    out = tfidf_logreg([claims], labels, {"dev": [["giá dầu không tăng", "giá dầu tăng"]]}, c=10)
    assert out["dev"] == [1, 0]


def test_tfidf_uses_separate_vocabulary_per_field():
    # The label depends only on the evidence field; a claim-only model cannot learn it.
    claims = ["cùng một câu"] * 8
    evidence = ["xác nhận đúng", "bác bỏ sai"] * 4
    labels = [0, 1] * 4
    out = tfidf_logreg([claims, evidence], labels, {"dev": [claims[:2], evidence[:2]]}, c=10)
    assert out["dev"] == [0, 1]


def test_tfidf_rejects_mismatched_fields():
    with pytest.raises(ValueError):
        tfidf_logreg([CLAIMS[:4]], LABELS, {}, c=1)
    with pytest.raises(ValueError):
        tfidf_logreg([CLAIMS * 2], LABELS * 2, {"dev": [CLAIMS, CLAIMS]}, c=1)


def test_select_prefers_smaller_c_on_ties():
    run = _load("run_baselines")
    grid = [
        {"c": 1.0, "dev_macro_f1": 0.5},
        {"c": 0.1, "dev_macro_f1": 0.5},
        {"c": 3.0, "dev_macro_f1": 0.4},
    ]
    assert run.select(grid)["c"] == 0.1


def _split(n, offset):
    claims = [CLAIMS[i % 5] + f" {i}" for i in range(n)]
    return {
        "id": list(range(offset, offset + n)),
        "Statement": claims,
        "Evidence": claims,
        "labels": [LABELS[i % 5] for i in range(n)],
        "group": [f"g{(offset + i) // 3}" for i in range(n)],
    }


def test_run_reports_every_system_with_row_level_predictions():
    run = _load("run_baselines")
    out = run.run({"train": _split(40, 0), "dev": _split(10, 100), "test": _split(10, 200)})
    assert set(out["systems"]) == {"B0_majority", "B1_tfidf_claim", "B2_tfidf_claim_evidence"}
    for system in out["systems"].values():
        assert len(system["predictions"]["test"]) == len(out["rows"]["test"]["gold"]) == 10
        assert 0 <= system["test"]["macro_f1"] <= 1
    assert len(out["systems"]["B1_tfidf_claim"]["dev_grid"]) == len(run.GRID)
    assert out["systems"]["B0_majority"]["selected"] == {"label": 0}
