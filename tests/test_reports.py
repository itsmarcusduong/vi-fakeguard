"""Report and README tables must be exactly what the report script prints from the results."""

import importlib.util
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
