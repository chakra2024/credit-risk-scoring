"""Load the saved model and predict the risk of a new applicant."""

import joblib
import pandas as pd

from src import config
from src.data import prepare_features


def load_model():
    """Load the saved model file."""
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Please run: python -m src.train")

    return joblib.load(config.MODEL_PATH)


def prepare_applicant(applicant, saved_model):
    """Turn the details of one applicant (a dictionary) into one row for the model."""
    if applicant["person_income"] <= 0:
        raise ValueError("The yearly income must be above 0.")

    applicant_table = pd.DataFrame([applicant])

    # The employment length can be empty. As a number column, it is filled with the median below.
    applicant_table["person_emp_length"] = applicant_table["person_emp_length"].astype(float)

    # Calculate the ratio ourselves, with 2 decimals like in the dataset
    ratio = applicant["loan_amnt"] / applicant["person_income"]
    applicant_table["loan_percent_income"] = round(ratio, 2)

    features = prepare_features(applicant_table)

    # One applicant has only one home ownership type, one loan purpose and so on.
    # Add the other 0/1 columns the model knows, filled with 0.
    features = features.reindex(columns=saved_model["columns"], fill_value=0)

    # Fill missing values with the medians of the training data
    return features.fillna(saved_model["medians"])


def predict_probability(features, saved_model):
    """Return the probability of default (between 0 and 1) for one prepared applicant."""
    return float(saved_model["model"].predict_proba(features)[0, 1])
