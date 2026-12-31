"""Tests for the decision rules, the credit score and the expected loss."""

import pytest

from src.decision import calculate_credit_score, calculate_expected_loss, make_decision


def test_low_risk_is_approved():
    assert make_decision(0.10) == "approve"


def test_medium_risk_is_reviewed():
    assert make_decision(0.30) == "review"


def test_high_risk_is_rejected():
    assert make_decision(0.80) == "reject"


def test_exact_limits_are_reviewed():
    assert make_decision(0.20) == "review"
    assert make_decision(0.50) == "review"


def test_score_is_600_at_50_to_1_odds():
    # 1 defaulter and 50 good customers = 1 out of 51
    assert calculate_credit_score(1 / 51) == 600


def test_half_the_odds_removes_20_points():
    # 1 defaulter and 25 good customers, so half the odds of 50 to 1
    assert calculate_credit_score(1 / 26) == 580


def test_score_works_for_0_and_100_percent_risk():
    assert calculate_credit_score(0) == 620
    assert calculate_credit_score(1) == 355


def test_expected_loss():
    # 50% risk x 10,000 loan x 45% loss
    assert calculate_expected_loss(0.50, 10000) == pytest.approx(2250)
