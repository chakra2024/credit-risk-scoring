"""Tests for scoring one new applicant, with a small model trained on 5 made-up loans."""

import pytest
from helpers import make_applicant, make_small_model

from src.explain import get_contributions, get_top_reasons
from src.predict import predict_probability, prepare_applicant


def test_loan_percent_income_is_calculated():
    features = prepare_applicant(make_applicant(), make_small_model())

    # 9,000 / 45,000
    assert features["loan_percent_income"].iloc[0] == 0.20


def test_applicant_has_the_same_columns_as_the_model():
    saved_model = make_small_model()

    features = prepare_applicant(make_applicant(), saved_model)

    assert features.columns.tolist() == saved_model["columns"]


def test_missing_employment_length_uses_the_median():
    applicant = make_applicant()
    applicant["person_emp_length"] = None

    features = prepare_applicant(applicant, make_small_model())

    # The median of 1, 2, 4, 8 and 10
    assert features["person_emp_length"].iloc[0] == 4


def test_income_of_zero_gives_an_error():
    applicant = make_applicant()
    applicant["person_income"] = 0

    with pytest.raises(ValueError):
        prepare_applicant(applicant, make_small_model())


def test_probability_is_between_0_and_1():
    saved_model = make_small_model()
    features = prepare_applicant(make_applicant(), saved_model)

    probability = predict_probability(features, saved_model)

    assert 0 <= probability <= 1


def test_three_reasons_are_returned():
    saved_model = make_small_model()
    features = prepare_applicant(make_applicant(), saved_model)

    reasons = get_top_reasons(get_contributions(features, saved_model))

    assert len(reasons) == 3


def test_reasons_are_sorted_by_size():
    contributions = {"person_income": 5, "loan_amnt": -20, "loan_intent": 10}

    reasons = get_top_reasons(contributions, number_of_reasons=2)

    assert reasons == ["Loan amount lowers the risk by 20 points", "Loan purpose raises the risk by 10 points"]
