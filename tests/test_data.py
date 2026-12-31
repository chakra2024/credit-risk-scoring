"""Tests for cleaning the data and preparing the features."""

import pandas as pd
import pytest

from src.data import clean_data, prepare_features


def test_impossible_age_is_removed():
    loans = pd.DataFrame({"person_age": [25, 40, 144], "person_emp_length": [2, 10, 5]})

    clean_loans = clean_data(loans)

    assert clean_loans["person_age"].tolist() == [25, 40]


def test_impossible_employment_length_is_removed():
    loans = pd.DataFrame({"person_age": [25, 40, 30], "person_emp_length": [2, 10, 123]})

    clean_loans = clean_data(loans)

    assert clean_loans["person_emp_length"].tolist() == [2, 10]


def test_missing_employment_length_is_kept():
    loans = pd.DataFrame({"person_age": [25, 40, 30], "person_emp_length": [2, 10, None]})

    clean_loans = clean_data(loans)

    assert len(clean_loans) == 3


def test_duplicate_rows_are_removed():
    loans = pd.DataFrame({"person_age": [25, 25, 40], "person_emp_length": [2, 2, 10]})

    clean_loans = clean_data(loans)

    assert len(clean_loans) == 2


def test_missing_column_gives_an_error():
    loans = pd.DataFrame({"person_income": [30000, 50000, 70000]})

    with pytest.raises(ValueError):
        prepare_features(loans)
