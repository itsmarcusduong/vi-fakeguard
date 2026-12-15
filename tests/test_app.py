import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
APP = str(ROOT / "app" / "streamlit_app.py")


def test_app_shows_a_verdict_with_the_stub(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("VI_FAKEGUARD_DEMO_STUB", "1")
    app = testing.AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert [h.value for h in app.subheader] == ["Refuted"]
    # the key sentence (index 1) is highlighted with its drop; the other is a caption
    assert app.info[0].value.startswith("Câu thứ hai.") and "0.60" in app.info[0].value
    assert any("Câu thứ nhất." in c.value for c in app.caption)
    hints = " ".join(m.value for m in app.markdown)
    assert "7" in hints and "Đà Nẵng" in hints
    assert not app.warning  # 0.95 is not below the threshold


def test_app_warns_on_low_confidence(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("VI_FAKEGUARD_DEMO_STUB", "1")
    app = testing.AppTest.from_file(APP, default_timeout=30).run()
    app.text_input[0].input("low confidence claim").run()
    app.button[0].click().run()
    assert "Low confidence" in app.warning[0].value


def test_demo_settings_are_the_m6_decisions():
    from vi_fakeguard.explain import DEMO

    results = json.loads((ROOT / "results" / "m6_explanations.json").read_text(encoding="utf-8"))
    assert results["status"] == "complete"
    assert results["decisions"] == DEMO
    # the app shows explanations with every verdict; an on-demand button is not implemented
    assert DEMO["explain_on_demand"] is False


def test_app_reports_empty_input(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("VI_FAKEGUARD_DEMO_STUB", "1")
    app = testing.AppTest.from_file(APP, default_timeout=30).run()
    app.text_input[0].input("   ").run()
    app.button[0].click().run()
    assert "claim and an article" in app.error[0].value
