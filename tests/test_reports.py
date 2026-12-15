"""Report and README tables must be exactly what the report script prints from the results."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("report_m2", ROOT / "scripts" / "report_m2.py")
report_m2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report_m2)


def test_m2_report_and_readme_tables_match_results():
    audit, split = report_m2.load()
    report = (ROOT / "docs" / "reports" / "v0.2.0.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m2.tables(audit, split):
        assert table in report
    for table in report_m2.readme_tables(audit, split):
        assert table in readme


def test_m2_tables_change_when_results_change():
    audit, split = report_m2.load()
    report = (ROOT / "docs" / "reports" / "v0.2.0.md").read_text(encoding="utf-8")
    split["shared_articles"]["test|train"]["keys"] = 1
    assert any(table not in report for table in report_m2.tables(audit, split))


def test_split_ids_cover_every_row_once():
    _, split = report_m2.load()
    ids = [i for s in ("train", "dev", "test") for i in split["ids"][s]]
    assert len(ids) == len(set(ids)) == sum(split["rows"].values())


_spec3 = importlib.util.spec_from_file_location("report_m3", ROOT / "scripts" / "report_m3.py")
report_m3 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(report_m3)


def test_m3_report_and_readme_tables_match_results():
    base, trans = report_m3.load()
    report = (ROOT / "docs" / "reports" / "v0.3.0.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m3.tables(base, trans):
        assert table in report
    for table in report_m3.readme_tables(base, trans):
        assert table in readme


def test_m3_stored_scores_equal_scores_recomputed_from_predictions():
    from vi_fakeguard.metrics import accuracy, macro_f1

    base, trans = report_m3.load()
    for sid, system in report_m3.systems(base, trans).items():
        for split in ("dev", "test"):
            gold = base["rows"][split]["gold"]
            pred = system["predictions"][split]
            assert round(macro_f1(gold, pred, (0, 1, 2)), 4) == system[split]["macro_f1"], sid
            assert round(accuracy(gold, pred), 4) == system[split]["accuracy"], sid


def test_m3_tables_change_when_predictions_change():
    base, trans = report_m3.load()
    report = (ROOT / "docs" / "reports" / "v0.3.0.md").read_text(encoding="utf-8")
    preds = base["systems"]["B1_tfidf_claim"]["predictions"]["test"]
    preds[:50] = [(y + 1) % 3 for y in preds[:50]]
    assert any(table not in report for table in report_m3.tables(base, trans))


def test_m3_reference_follows_the_protocol_rule():
    base, trans = report_m3.load()
    assert report_m3.m4_reference(base, trans) == "B1"


_spec31 = importlib.util.spec_from_file_location("report_m31", ROOT / "scripts" / "report_m31.py")
report_m31 = importlib.util.module_from_spec(_spec31)
_spec31.loader.exec_module(report_m31)


def test_m31_report_and_readme_tables_match_results():
    loaded = report_m31.load()
    report = (ROOT / "docs" / "reports" / "v0.3.1.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m31.tables(*loaded):
        assert table in report
    for table in report_m31.readme_tables(*loaded):
        assert table in readme


def test_m31_stored_scores_equal_recomputed_scores_and_gate_holds():
    from vi_fakeguard.metrics import macro_f1

    base, _, m31 = report_m31.load()
    for seed in m31["seeds"].values():
        for split in ("dev", "test"):
            gold = base["rows"][split]["gold"]
            pred = seed["predictions"][split]
            assert round(macro_f1(gold, pred, (0, 1, 2)), 4) == seed[split]["macro_f1"]
    gate = m31["reproduction_gate"]
    assert gate["passed"] and gate["rerun_dev_macro_f1"][0] == gate["rerun_dev_macro_f1"][1]


def test_m31_reference_follows_the_dev_rule():
    assert report_m31.m4_reference(*report_m31.load()) == "B1"


_spec4 = importlib.util.spec_from_file_location("report_m4", ROOT / "scripts" / "report_m4.py")
report_m4 = importlib.util.module_from_spec(_spec4)
_spec4.loader.exec_module(report_m4)


def test_m4_report_and_readme_tables_match_results():
    loaded = report_m4.load()
    report = (ROOT / "docs" / "reports" / "v0.4.0.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m4.tables(*loaded):
        assert table in report
    for table in report_m4.readme_tables(*loaded):
        assert table in readme


def test_m4_stored_scores_equal_recomputed_scores():
    from vi_fakeguard.metrics import macro_f1

    base, _, m4 = report_m4.load()
    for variant in m4["variants"].values():
        assert len(variant["seeds"]) == 3
        for seed in variant["seeds"].values():
            for split in ("dev", "test"):
                gold = base["rows"][split]["gold"]
                pred = seed["predictions"][split]
                assert round(macro_f1(gold, pred, (0, 1, 2)), 4) == seed[split]["macro_f1"]
    assert m4["reproduction_gate"]["passed"] and m4["status"] == "complete"


def test_m4_decision_follows_the_protocol_rule():
    assert report_m4.decision(*report_m4.load()) == {"E1": True, "E2": True}


def test_m4_decision_needs_both_references(monkeypatch):
    loaded = report_m4.load()

    def fake_interval(base, sys_, a, b, split):
        # E beats B1 but ties B3e
        return {"low": 0.01 if a == "B1" else -0.01, "high": 0.1, "delta": 0.05}

    monkeypatch.setattr(report_m4, "interval", fake_interval)
    assert report_m4.decision(*loaded) == {"E1": False, "E2": False}


_spec5 = importlib.util.spec_from_file_location("report_m5", ROOT / "scripts" / "report_m5.py")
report_m5 = importlib.util.module_from_spec(_spec5)
_spec5.loader.exec_module(report_m5)


def test_model_card_and_report_tables_match_results():
    tables = report_m5.tables(*report_m5.load())
    card = (ROOT / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")
    report = (ROOT / "docs" / "reports" / "v1.0.0.md").read_text(encoding="utf-8")
    for table in tables:
        assert table in card
    for table in tables[1:]:
        assert table in report


def test_published_model_passed_every_gate():
    export, smoke = report_m5.load()
    assert export["status"] == smoke["status"] == "complete"
    assert export["retrain_gate"]["passed"] and export["reload_gate"]["passed"]
    assert export["retrieval_parity"] and smoke["cpu_gate"]["passed"] and smoke["streamlit_health"]


def test_readme_headline_numbers_match_results():
    s = report_m4.systems(*report_m4.load())
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    headline = readme.split("**In short:**", 1)[1].split("\n\n", 1)[0]
    assert f"{s['E2']['test']['macro_f1']:.3f}" in headline
    assert f"{s['B3e']['test']['macro_f1']:.3f}" in headline


_spec6 = importlib.util.spec_from_file_location("report_m6", ROOT / "scripts" / "report_m6.py")
report_m6 = importlib.util.module_from_spec(_spec6)
_spec6.loader.exec_module(report_m6)


def test_m6_readme_tables_match_results():
    results = report_m6.load()
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for table in report_m6.readme_tables(results):
        assert table in readme


def test_m6_run_passed_its_gate_and_decided_on_dev_only():
    results = report_m6.load()
    assert results["status"] == "complete" and results["gate"]["passed"]
    sys_path = str(ROOT / "scripts")
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    spec = importlib.util.spec_from_file_location(
        "run_explanations", ROOT / "scripts" / "run_explanations.py"
    )
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    dev = dict(results["dev"])
    # recompute decisions A and B from the stored dev measures (C needs per-claim inputs)
    redo = run.decide(
        {**dev, "warning_inputs": {"max_prob": [1.0], "correct": [True]}},
        results["speed"]["seconds_per_claim_single"],
    )
    for key in ("occlusion_wording", "show_hints", "explain_on_demand"):
        assert redo[key] == results["decisions"][key]


def test_m6_model_card_tables_match_results():
    results = report_m6.load()
    card = (ROOT / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")
    for table in report_m6.tables(results):
        assert table in card
    warning = results["dev"]["warning"]
    assert f"{1 - warning['share_warned']:.1%}" in card
    assert f"{1 - warning['accuracy_not_warned']:.1%}" in card


def test_m6_report_tables_match_results():
    report = (ROOT / "docs" / "reports" / "v1.1.0.md").read_text(encoding="utf-8")
    for table in report_m6.tables(report_m6.load()):
        assert table in report
