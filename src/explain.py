"""Explain the prediction for one applicant with SHAP."""

import shap

from src import config


def get_contributions(features, saved_model):
    """Return how much each feature raises or lowers the risk (in percentage points)."""
    explainer = shap.TreeExplainer(saved_model["model"])

    # First applicant, all columns, position 1 = default
    shap_values = explainer(features).values[0, :, 1]

    contributions = {}
    for feature in config.FEATURE_NAMES:
        total = 0
        for column, value in zip(features.columns, shap_values):
            # Text features have several 0/1 columns, for example loan_intent_MEDICAL.
            # We add them up to get one number per feature.
            if column == feature or column.startswith(feature + "_"):
                total = total + value * 100
        contributions[feature] = float(total)

    return contributions


def get_top_reasons(contributions, number_of_reasons=3):
    """Return the biggest contributions as short sentences."""
    # Sort by size, whether the risk goes up or down
    sorted_features = sorted(contributions, key=lambda name: abs(contributions[name]), reverse=True)

    reasons = []
    for feature in sorted_features[:number_of_reasons]:
        points = contributions[feature]
        direction = "raises" if points > 0 else "lowers"
        reasons.append(f"{config.FEATURE_NAMES[feature]} {direction} the risk by {abs(points):.0f} points")

    return reasons
