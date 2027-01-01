"""Tests for the Loan Officer App."""

from helpers import use_test_files
from streamlit.testing.v1 import AppTest

from src import config

APP_FILE = str(config.PROJECT_FOLDER / "app" / "streamlit_app.py")


def test_page_opens_without_a_result():
    page = AppTest.from_file(APP_FILE, default_timeout=30).run()

    assert not page.exception
    assert page.title[0].value == "Loan Officer App"
    assert len(page.metric) == 0


def test_button_shows_the_result(tmp_path, monkeypatch):
    use_test_files(tmp_path, monkeypatch)
    page = AppTest.from_file(APP_FILE, default_timeout=30).run()

    page.button[0].click().run()

    assert not page.exception
    assert [metric.label for metric in page.metric] == ["Default risk", "Credit score", "Expected loss"]
