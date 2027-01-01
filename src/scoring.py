"""Score one applicant. Used by both the API and the web app, so they give the same result."""

from src.decision import calculate_credit_score, calculate_expected_loss, make_decision
from src.explain import get_contributions, get_top_reasons
from src.predict import load_model, predict_probability, prepare_applicant


def score_applicant(applicant):
    """Return the full result, and the effect of each feature (needed for the chart)."""
    saved_model = load_model()
    features = prepare_applicant(applicant, saved_model)
    probability = predict_probability(features, saved_model)
    contributions = get_contributions(features, saved_model)

    result = {
        "default_probability": round(probability, 2),
        "credit_score": calculate_credit_score(probability),
        "decision": make_decision(probability),
        "expected_loss": round(calculate_expected_loss(probability, applicant["loan_amnt"])),
        "top_reasons": get_top_reasons(contributions),
    }
    return result, contributions
