# Explainable Credit Risk Scoring & Loan Decision App

[![CI](https://github.com/chakra2024/credit-risk-scoring/actions/workflows/ci.yml/badge.svg)](https://github.com/chakra2024/credit-risk-scoring/actions/workflows/ci.yml)

**Live app: [loan-officer-app.streamlit.app](https://loan-officer-app.streamlit.app/)** (it may need a minute to wake up)

## Introduction

When someone applies for a loan, the bank must judge whether they will pay it back. This project supports that decision with machine learning. It learns from about 32,000 past loans, predicts the risk that a new applicant will default (not pay back the loan), and explains the main reasons in plain words. It covers the full path from data analysis and modeling to a tested API and a live web app that a loan officer could use.

![Loan Officer App showing a decision and its main reasons](docs/images/app.png)

## Business problem

> *Should the bank approve this loan application, and why?*

Each loan decision can go wrong in two ways:

- **Approving someone who defaults:** the bank can lose a large part of the loan.
- **Rejecting someone who would have paid:** the bank loses the interest and a good customer.

The first mistake usually costs much more. Checking every application by hand is also slow, and two loan officers may judge the same applicant differently. And when a loan is refused, the bank should be able to say why.

## How this project solves it

| The bank needs to... | What the project does |
|---|---|
| Know how risky an applicant is | Predicts the probability of default and shows it as a credit score |
| Decide quickly and in the same way for everyone | Uses clear rules: approve low risks, reject high risks, and send unclear cases to a person |
| Know how much money is at stake | Calculates the expected loss of each loan |
| Explain each decision | Shows the top 3 reasons and a chart, using SHAP |
| Look up a decision later | Saves every decision with its reasons in an audit log |

On the test loans, 68% of the applications were approved, and 8% of these defaulted, compared with 22% of all loans. Only 18% needed a manual review.

## How it works

```mermaid
flowchart LR
    data[Loan data] --> train[Training<br>src/train.py]
    train --> model[Saved model]
    model --> logic[Scoring functions<br>src/]
    officer([Loan officer]) --> app[Streamlit app]
    systems([Other programs]) --> api[FastAPI]
    app --> logic
    api --> logic
    app --> log[(SQLite<br>audit log)]
    api --> log
```

The web app is for people, and the API is for other programs. Both use the same functions, so they give the same decision. Every decision is saved with its reasons and the model version.

## Results

The data is the public [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) from Kaggle, with about 32,000 loans. About 22% of them defaulted. All results are for 6,482 test loans that the model did not see during training.

| Model | ROC-AUC | Recall | Precision |
|---|---|---|---|
| Logistic Regression | 0.805 | 40% | 74% |
| Random Forest | 0.874 | 56% | 88% |
| **Random Forest without age (final model)** | **0.870** | **55%** | **85%** |

- **Recall:** the share of real defaulters that the model finds.
- **Precision:** the share of flagged loans that really defaulted.

**Why this model?**
- Random Forest was better than Logistic Regression on every metric.
- None of these models use the loan grade and the interest rate. The lender sets them after its own risk check, so the model would partly copy the lender's opinion. With them, Random Forest reached a ROC-AUC of 0.933.
- Age is left out because it is sensitive in lending, and the model is almost as good without it.

**What matters most?** The size of the loan compared with the income, the income itself, and home ownership. The chart below explains one applicant: red bars raise the risk, and blue bars lower it. For example, this person has no earlier default, which lowers the risk by 4 points.

![Chart with the effect of each detail on the risk of one applicant](docs/images/shap_chart.png)

## Banking concepts

**Decision rules:** the predicted risk decides what happens to the application.

| Predicted risk | Decision | Share of test loans | Really defaulted |
|---|---|---|---|
| Below 20% | Approve | 68% | 8% |
| 20% to 50% | Review by a person | 18% | 27% |
| Above 50% | Reject | 14% | 86% |

**Credit score:** the same risk shown as points, where a higher score is safer. A score of 600 means 50 good customers for every defaulter, and every 20 points more doubles these odds.

**Expected loss:** `risk × loan amount × 45%`, where 45% is the assumed share of the loan that is lost when a customer defaults. For the test loans, the total expected loss is about 7.0 million, very close to the real loss under the same assumption.

**Fairness check:** 66% of applicants under 25 are approved, 69% from 25 to 40, and 74% from 41 to 60. These differences follow the real default rates of the groups. There were too few applicants over 60 (18) to draw a conclusion.

## Tech stack

| Tool | Used for |
|---|---|
| pandas, scikit-learn, matplotlib, seaborn, Jupyter | Data analysis and modeling |
| SHAP | Explaining the predictions |
| FastAPI | Loan decision API |
| SQLite | Audit log of every decision |
| Streamlit | Web app |
| pytest, ruff, GitHub Actions | Automatic tests and code style checks |

## Project structure

```
├── api/main.py              # Loan decision API
├── app/streamlit_app.py     # Web app
├── docs/images/             # Screenshots
├── models/                  # Final trained model
├── notebooks/               # 01 data analysis, 02 modeling, 03 explanations and decisions
├── src/                     # Cleaning, training, scoring, explanations and audit log
├── tests/                   # Automatic tests
└── requirements.txt
```

## How to run it

You need Python 3.11. The trained model is included, so you can start the app without the dataset.

**1. Get the code and install the packages**

```bash
git clone https://github.com/chakra2024/credit-risk-scoring.git
cd credit-risk-scoring
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux (use this line instead)
pip install -r requirements.txt
```

**2. Start the web app** and open http://localhost:8501

```bash
streamlit run app/streamlit_app.py
```

**3. Start the API** and open http://localhost:8000/docs to try it

```bash
uvicorn api.main:app
```

![Test page of the loan decision API](docs/images/api_docs.png)

**4. Run the tests and the code style check**

```bash
pytest
ruff check .
```

**5. Train the model again (optional).** Download the [dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) and save it as `data/raw/credit_risk_dataset.csv`. The notebooks need this file too.

```bash
python -m src.train
```

## Limitations

- Some defaulters look safe on paper. Of all defaulters in the test data, 54% were rejected, 22% were sent to a person for review, and 24% were approved because their predicted risk was below 20%.
- The dataset has no dates, so the model could not be tested on later loans.
- The data only contains loans with a known result, not applicants who were rejected.
- This is a demo without a login, and the online decision history can be lost when the app restarts.

## Future improvements

- **Find more defaulters:** tune the model and choose the decision limits based on what each mistake costs the bank.
- **Test over time:** use data with dates, to check that the model still works on later loans.
- **Keep decisions safely:** add a login and a permanent online database.
- **Track experiments:** use MLflow to compare model versions.
