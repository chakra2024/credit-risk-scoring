"""Loan Officer App. Run with: streamlit run app/streamlit_app.py"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import streamlit as st

# Let Python find the src folder, because this file is inside the app folder
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src import config
from src.decision import calculate_credit_score, calculate_expected_loss, make_decision
from src.explain import get_contributions, get_top_reasons
from src.predict import load_model, predict_probability, prepare_applicant

# Draw charts as pictures only. Opening chart windows can crash a web app
matplotlib.use("Agg")

# Text shown on the page, and the value the model knows
HOME_OWNERSHIP = {"Rent": "RENT", "Own": "OWN", "Mortgage": "MORTGAGE", "Other": "OTHER"}
LOAN_PURPOSE = {
    "Medical": "MEDICAL",
    "Education": "EDUCATION",
    "Personal": "PERSONAL",
    "Home improvement": "HOMEIMPROVEMENT",
    "Debt consolidation": "DEBTCONSOLIDATION",
    "Business venture": "VENTURE",
}
EARLIER_DEFAULT = {"No": "N", "Yes": "Y"}


def show_form():
    """Show the form. Return the applicant details, or None if the button was not clicked."""
    with st.form("applicant_form"):
        left, right = st.columns(2)

        # The limits are the smallest and largest values in the dataset
        income = left.number_input("Yearly income", min_value=4000, max_value=6000000, value=45000, step=1000)
        loan_amount = right.number_input("Loan amount", min_value=500, max_value=35000, value=9000, step=500)

        home_ownership = left.selectbox("Home ownership", list(HOME_OWNERSHIP))
        loan_purpose = right.selectbox("Loan purpose", list(LOAN_PURPOSE))

        employment_years = left.slider("Years in employment", 0, config.MAX_EMPLOYMENT_YEARS, 3)
        credit_history_years = right.slider("Years of credit history", 2, 30, 4)

        employment_unknown = left.checkbox("Employment length unknown")
        earlier_default = right.selectbox("Earlier default", list(EARLIER_DEFAULT))

        clicked = st.form_submit_button("Check application", type="primary")

    if not clicked:
        return None

    return {
        "person_income": income,
        "person_home_ownership": HOME_OWNERSHIP[home_ownership],
        "person_emp_length": None if employment_unknown else employment_years,
        "loan_intent": LOAN_PURPOSE[loan_purpose],
        "loan_amnt": loan_amount,
        "cb_person_default_on_file": EARLIER_DEFAULT[earlier_default],
        "cb_person_cred_hist_length": credit_history_years,
    }


def show_decision(decision):
    """Show the decision in green, orange or red."""
    if decision == "approve":
        st.success("**Decision: Approve** – the default risk is low.", icon="✅")
    elif decision == "review":
        st.warning("**Decision: Review** – a person should look at this application.", icon="⚠️")
    else:
        st.error("**Decision: Reject** – the default risk is high.", icon="⛔")


def draw_reasons_chart(contributions):
    """Draw one bar per feature: red raises the risk, blue lowers it."""
    # Smallest first, because matplotlib draws the first bar at the bottom
    features = sorted(contributions, key=lambda name: abs(contributions[name]))
    names = [config.FEATURE_NAMES[feature] for feature in features]
    points = [contributions[feature] for feature in features]
    colors = ["#d03b3b" if value > 0 else "#2a78d6" for value in points]

    figure, ax = plt.subplots(figsize=(8, 4))
    bars = ax.barh(names, points, color=colors, height=0.6)
    ax.bar_label(bars, fmt="%+.0f", padding=4)
    ax.axvline(0, color="gray", linewidth=1)
    ax.margins(x=0.15)  # room for the numbers next to the bars
    ax.set_xlabel("Effect on the default risk (percentage points)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    figure.tight_layout()
    return figure


def show_result(applicant):
    """Calculate and show the full result for one applicant."""
    saved_model = load_model()
    features = prepare_applicant(applicant, saved_model)
    probability = predict_probability(features, saved_model)
    contributions = get_contributions(features, saved_model)
    expected_loss = calculate_expected_loss(probability, applicant["loan_amnt"])

    show_decision(make_decision(probability))

    column_1, column_2, column_3 = st.columns(3)
    column_1.metric("Default risk", f"{probability:.0%}")
    column_2.metric("Credit score", calculate_credit_score(probability))
    column_3.metric("Expected loss", f"{expected_loss:,.0f}")

    st.subheader("Main reasons")
    for reason in get_top_reasons(contributions):
        st.write("-", reason)

    st.subheader("Effect of each detail")
    figure = draw_reasons_chart(contributions)
    st.pyplot(figure)
    plt.close(figure)
    st.caption("Compared with the average risk. Red bars raise the risk, blue bars lower it.")


st.set_page_config(page_title="Loan Officer App", page_icon="🏦")
st.title("Loan Officer App")
st.write("Check the default risk of a loan application and see the reasons behind the decision.")
st.caption("Demo project trained on a public dataset. Not for real loan decisions. Nothing you enter is saved.")

applicant = show_form()
if applicant is not None:
    show_result(applicant)
