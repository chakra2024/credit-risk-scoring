"""Turn the probability of default into a decision, a credit score and an expected loss."""

import math

from src import config


def make_decision(default_probability):
    """Return approve, review or reject."""
    if default_probability < config.APPROVE_BELOW:
        return "approve"
    if default_probability > config.REJECT_ABOVE:
        return "reject"
    return "review"


def calculate_credit_score(default_probability):
    """Turn the probability into points. A higher score means a safer customer."""
    factor = config.POINTS_TO_DOUBLE_ODDS / math.log(2)
    offset = config.BASE_SCORE - factor * math.log(config.BASE_ODDS)

    # Keep the probability between 1% and 99%, because the formula cannot use exactly 0 or 1
    probability = max(config.MIN_PROBABILITY, min(config.MAX_PROBABILITY, default_probability))

    odds = (1 - probability) / probability
    return round(offset + factor * math.log(odds))


def calculate_expected_loss(default_probability, loan_amount):
    """Return the amount of money the bank can expect to lose on this loan."""
    return default_probability * loan_amount * config.LOSS_RATE
