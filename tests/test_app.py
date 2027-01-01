"""Tests for the Loan Officer App."""

from helpers import use_test_files
from streamlit.testing.v1 import AppTest

from src import config
from src.database import get_recent_decisions

APP_FILE = str(config.PROJECT_FOLDER / "app" / "streamlit_app.py")


def open_page(tmp_path, monkeypatch):
    """Open the app with a small model and an empty database."""
    use_test_files(tmp_path, monkeypatch)
    return AppTest.from_file(APP_FILE, default_timeout=30).run()


def test_page_opens_without_a_result(tmp_path, monkeypatch):
    page = open_page(tmp_path, monkeypatch)

    assert not page.exception
    assert page.title[0].value == "Loan Officer App"
    assert len(page.metric) == 0


def test_new_application_shows_the_result_and_saves_it(tmp_path, monkeypatch):
    page = open_page(tmp_path, monkeypatch)

    page.button[0].click().run()  # Check application

    assert not page.exception
    assert [metric.label for metric in page.metric] == ["Default risk", "Credit score", "Expected loss"]
    assert len(get_recent_decisions()) == 1


def test_saved_decision_can_be_found_by_number(tmp_path, monkeypatch):
    page = open_page(tmp_path, monkeypatch)
    page.button[0].click().run()  # Check application

    page.button[1].click().run()  # Show decision, number 1

    assert not page.exception
    assert [metric.label for metric in page.metric] == ["Default risk", "Credit score", "Model version"]
    assert len(get_recent_decisions()) == 1  # searching does not save anything


def test_unknown_number_gives_a_message(tmp_path, monkeypatch):
    page = open_page(tmp_path, monkeypatch)

    page.button[1].click().run()  # Show decision, number 1

    assert not page.exception
    assert page.info[-1].value == "There is no decision with number 1."
