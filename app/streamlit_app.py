"""Loan Officer App. Run with: streamlit run app/streamlit_app.py"""

import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Let Python find the src folder, because this file is inside the app folder
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src import config
from src.database import get_decision, get_recent_decisions, save_decision
from src.scoring import score_applicant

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


def show_reasons(reasons):
    """Show the top reasons as a list."""
    st.subheader("Main reasons")
    for reason in reasons:
        st.write("-", reason)


def show_new_application():
    """First tab: score a new applicant, save the decision and show the result."""
    applicant = show_form()
    if applicant is None:
        return

    result, contributions = score_applicant(applicant)
    decision_number = save_decision(applicant, result)

    show_decision(result["decision"])
    st.write(f"Saved as decision **{decision_number}**")

    column_1, column_2, column_3 = st.columns(3)
    column_1.metric("Default risk", f"{result['default_probability']:.0%}")
    column_2.metric("Credit score", result["credit_score"])
    column_3.metric("Expected loss", f"{result['expected_loss']:,}")

    show_reasons(result["top_reasons"])

    st.subheader("Effect of each detail")
    figure = draw_reasons_chart(contributions)
    st.pyplot(figure)
    plt.close(figure)
    st.caption("Compared with the average risk. Red bars raise the risk, blue bars lower it.")


def show_recent_decisions():
    """Show the last 10 decisions as a table."""
    st.subheader("Last 10 decisions")
    decisions = get_recent_decisions()
    if not decisions:
        st.info("No decisions saved yet.")
        return

    table_rows = []
    for decision in decisions:
        table_rows.append(
            {
                "Number": decision["id"],
                "Time": decision["decided_at"][:16].replace("T", " "),
                "Income": f"{decision['applicant']['person_income']:,.0f}",
                "Loan amount": f"{decision['applicant']['loan_amnt']:,.0f}",
                "Default risk": f"{decision['default_probability']:.0%}",
                "Credit score": decision["credit_score"],
                "Decision": decision["decision"].capitalize(),
            }
        )
    st.dataframe(pd.DataFrame(table_rows), hide_index=True)


def show_saved_decision(decision):
    """Show the details of one saved decision."""
    show_decision(decision["decision"])

    column_1, column_2, column_3 = st.columns(3)
    column_1.metric("Default risk", f"{decision['default_probability']:.0%}")
    column_2.metric("Credit score", decision["credit_score"])
    column_3.metric("Model version", decision["model_version"])

    show_reasons(decision["top_reasons"])

    st.subheader("Applicant details")
    for feature, value in decision["applicant"].items():
        if value is None:
            value = "Unknown"
        elif not isinstance(value, str):
            value = f"{value:,.10g}"  # for example 45,000 instead of 45000.0
        st.write(f"- {config.FEATURE_NAMES[feature]}: {value}")


def show_past_decisions():
    """Second tab: the last 10 decisions, and a search by decision number."""
    show_recent_decisions()

    st.subheader("Find a decision")
    with st.form("search_form"):
        decision_number = st.number_input("Decision number", min_value=1, step=1)
        clicked = st.form_submit_button("Show decision")

    if clicked:
        decision = get_decision(decision_number)
        if decision is None:
            st.info(f"There is no decision with number {decision_number}.")
        else:
            show_saved_decision(decision)


st.set_page_config(page_title="Loan Officer App", page_icon="🏦")
st.title("Loan Officer App")
st.write("Check the default risk of a loan application and see the reasons behind the decision.")
st.caption(
    "Demo project trained on a public dataset. Not for real loan decisions. "
    "Please use made-up details: entries are saved and visible to other visitors."
)

new_application_tab, past_decisions_tab = st.tabs(["New application", "Past decisions"])
with new_application_tab:
    show_new_application()
with past_decisions_tab:
    show_past_decisions()
