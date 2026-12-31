"""A small model and a made-up applicant, used by several tests."""

import pandas as pd

from src.data import prepare_features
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
