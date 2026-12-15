from pathlib import Path

import pytest

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")


def test_app_shows_a_verdict_with_the_stub(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("VI_FAKEGUARD_DEMO_STUB", "1")
    app = testing.AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception
    app.button[0].click().run()
    assert [h.value for h in app.subheader] == ["Refuted"]
    assert app.info[0].value


def test_app_reports_empty_input(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("VI_FAKEGUARD_DEMO_STUB", "1")
    app = testing.AppTest.from_file(APP, default_timeout=30).run()
    app.text_input[0].input("   ").run()
    app.button[0].click().run()
    assert "claim and an article" in app.error[0].value
