"""Tests for scoring one new applicant, with a small model trained on 5 made-up loans."""

import pandas as pd
import pytest

from src.data import prepare_features
from src.explain import get_contributions, get_top_reasons
from src.predict import predict_probability, prepare_applicant
from src.train import train_model


def make_small_model():
    """Train a model on 5 made-up loans, because the real dataset is not on GitHub."""
    loans = pd.DataFrame(
        {
            "person_income": [20000, 80000, 25000, 90000, 60000],
            "person_home_ownership": ["RENT", "OWN", "RENT", "MORTGAGE", "OWN"],
            "person_emp_length": [1, 8, 2, 10, 4],
            "loan_intent": ["MEDICAL", "EDUCATION", "MEDICAL", "PERSONAL", "EDUCATION"],
            "loan_amnt": [10000, 5000, 12000, 6000, 4000],
            "loan_percent_income": [0.50, 0.06, 0.48, 0.07, 0.07],
            "cb_person_default_on_file": ["Y", "N", "Y", "N", "N"],
            "cb_person_cred_hist_length": [2, 10, 3, 12, 6],
        }
    )
    loan_status = pd.Series([1, 0, 1, 0, 0])
    return train_model(prepare_features(loans), loan_status)


def make_applicant():
    """Return the details of one made-up applicant."""
    return {
        "person_income": 45000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3,
        "loan_intent": "MEDICAL",
        "loan_amnt": 9000,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4,
    }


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
