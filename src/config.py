"""Settings used across the project, kept in one place."""

from pathlib import Path

# Folders and files
PROJECT_FOLDER = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_FOLDER / "data" / "raw" / "credit_risk_dataset.csv"
MODEL_PATH = PROJECT_FOLDER / "models" / "credit_model.joblib"
DATABASE_PATH = PROJECT_FOLDER / "data" / "decisions.db"

# Saved with every decision. Change it when a new model is trained
MODEL_VERSION = "1.0"

# The same seed gives the same results every time
RANDOM_SEED = 42

# Columns
TARGET_COLUMN = "loan_status"
LENDER_COLUMNS = ["loan_grade", "loan_int_rate"]  # set by the lender, not used by the model
AGE_COLUMN = "person_age"  # sensitive in lending, not used by the model

# Features used by the model, with a plain name for the explanations
FEATURE_NAMES = {
    "person_income": "Yearly income",
    "person_home_ownership": "Home ownership",
    "person_emp_length": "Years in employment",
    "loan_intent": "Loan purpose",
    "loan_amnt": "Loan amount",
    "loan_percent_income": "Loan as a share of income",
    "cb_person_default_on_file": "Earlier default",
    "cb_person_cred_hist_length": "Years of credit history",
}

# Limits used to remove impossible values
MAX_AGE = 100
MAX_EMPLOYMENT_YEARS = 60

# Decision rules: below the first limit = approve, above the second = reject,
# in between = manual review
APPROVE_BELOW = 0.20
REJECT_ABOVE = 0.50

# Credit score: 600 points means 50 good customers for every defaulter,
# and every 20 points more doubles these odds
BASE_SCORE = 600
BASE_ODDS = 50
POINTS_TO_DOUBLE_ODDS = 20

# The score formula cannot use a probability of exactly 0 or 1
MIN_PROBABILITY = 0.01
MAX_PROBABILITY = 0.99

# Assumed share of the loan that the bank loses when a customer defaults
LOSS_RATE = 0.45
