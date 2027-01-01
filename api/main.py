"""Loan decision API. Run with: uvicorn api.main:app"""

from typing import Literal

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src import config
from src.database import get_recent_decisions, save_decision
from src.scoring import score_applicant

app = FastAPI(title="Loan decision API")


class ApplicantDetails(BaseModel):
    """The details of one applicant. FastAPI returns an error if a value is not allowed."""

    person_income: float = Field(gt=0, description="Yearly income", examples=[45000])
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: float | None = Field(
        default=None,
        ge=0,
        le=config.MAX_EMPLOYMENT_YEARS,
        description="Years in employment, can be left empty",
        examples=[3],
    )
    loan_intent: Literal["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]
    loan_amnt: float = Field(gt=0, description="Loan amount", examples=[9000])
    cb_person_default_on_file: Literal["Y", "N"] = Field(description="Earlier default", examples=["N"])
    cb_person_cred_hist_length: int = Field(ge=0, description="Years of credit history", examples=[4])


@app.get("/", include_in_schema=False)
def start_page():
    """Open the test page when someone visits the start address."""
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    """Show that the API is running."""
    return {"status": "ok"}


@app.post("/score-application")
def score_application(applicant_details: ApplicantDetails):
    """Return the full loan decision for one applicant and save it in the audit log."""
    applicant = applicant_details.model_dump()  # turn the input into a dictionary

    result, _ = score_applicant(applicant)  # the API does not need the chart values
    save_decision(applicant, result)
    return result


@app.get("/decisions/recent")
def recent_decisions():
    """Return the last 10 decisions, newest first."""
    return get_recent_decisions()
