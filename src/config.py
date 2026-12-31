"""Settings used across the project, kept in one place."""

from pathlib import Path

# Folders and files
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_FOLDER / "data" / "raw" / "credit_risk_dataset.csv"

# The same seed gives the same results every time
RANDOM_SEED = 42

# Columns
TARGET_COLUMN = "loan_status"
LENDER_COLUMNS = ["loan_grade", "loan_int_rate"]  # set by the lender, not used by the model

# Limits used to remove impossible values
MAX_AGE = 100
MAX_EMPLOYMENT_YEARS = 60
