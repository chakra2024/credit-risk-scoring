"""Tests for the loan decision API and the audit log."""

import joblib
from fastapi.testclient import TestClient
from helpers import make_applicant, make_small_model

from api.main import app
from src import config

# Sends requests to the API without starting a server
client = TestClient(app)


def use_test_files(tmp_path, monkeypatch):
    """Use a small model and an empty database in a temporary folder, not the real files.

    tmp_path and monkeypatch come from pytest: a temporary folder, and a way
    to change a setting for one test only.
    """
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "model.joblib")
    monkeypatch.setattr(config, "DATABASE_PATH", tmp_path / "decisions.db")
    joblib.dump(make_small_model(), config.MODEL_PATH)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_applicant_gets_a_full_decision(tmp_path, monkeypatch):
    use_test_files(tmp_path, monkeypatch)

    response = client.post("/score-application", json=make_applicant())
    result = response.json()

    assert response.status_code == 200
    assert 0 <= result["default_probability"] <= 1
    assert result["decision"] in ["approve", "review", "reject"]
    assert "credit_score" in result
    assert "expected_loss" in result
    assert len(result["top_reasons"]) == 3


def test_decision_is_saved_in_the_audit_log(tmp_path, monkeypatch):
    use_test_files(tmp_path, monkeypatch)

    result = client.post("/score-application", json=make_applicant()).json()
    saved_decisions = client.get("/decisions/recent").json()

    assert len(saved_decisions) == 1
    assert saved_decisions[0]["applicant"] == make_applicant()
    assert saved_decisions[0]["decision"] == result["decision"]
    assert saved_decisions[0]["model_version"] == config.MODEL_VERSION


def test_wrong_value_gives_an_error_and_is_not_saved(tmp_path, monkeypatch):
    use_test_files(tmp_path, monkeypatch)
    applicant = make_applicant()
    applicant["person_home_ownership"] = "RENTT"

    response = client.post("/score-application", json=applicant)

    assert response.status_code == 422
    assert client.get("/decisions/recent").json() == []
