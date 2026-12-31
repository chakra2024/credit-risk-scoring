"""Load and clean the loan data, and prepare the features for the model."""

import pandas as pd

from src import config


def load_data():
    """Read the raw CSV file."""
    if not config.RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found. Please save it here: {config.RAW_DATA_PATH}")

    return pd.read_csv(config.RAW_DATA_PATH)


def clean_data(loans):
    """Remove rows with impossible values and duplicate rows."""
    impossible_age = loans["person_age"] > config.MAX_AGE
    impossible_employment = loans["person_emp_length"] > config.MAX_EMPLOYMENT_YEARS

    clean_loans = loans[~impossible_age & ~impossible_employment]
    return clean_loans.drop_duplicates()


def prepare_features(loans):
    """Keep only the model features and turn text columns into 0/1 columns."""
    feature_columns = list(config.FEATURE_NAMES)

    missing_columns = [column for column in feature_columns if column not in loans.columns]
    if missing_columns:
        raise ValueError(f"These columns are missing: {missing_columns}")

    return pd.get_dummies(loans[feature_columns], dtype=int)
