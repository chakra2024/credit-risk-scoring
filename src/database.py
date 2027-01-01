"""Save every loan decision in a SQLite database (the audit log)."""

import json
import sqlite3
from datetime import datetime

from src import config


def open_database():
    """Open the database. The file and the table are created the first time."""
    config.DATABASE_PATH.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(config.DATABASE_PATH)

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY,
            decided_at TEXT,
            applicant TEXT,
            default_probability REAL,
            credit_score INTEGER,
            decision TEXT,
            top_reasons TEXT,
            model_version TEXT
        )
        """
    )
    return connection


def save_decision(applicant, result):
    """Save one decision as a new row and return its number."""
    # Local date and time, with the time zone
    decided_at = datetime.now().astimezone().isoformat(timespec="seconds")

    connection = open_database()
    # The ? marks are filled with the values below, in the same order
    cursor = connection.execute(
        """
        INSERT INTO decisions
            (decided_at, applicant, default_probability, credit_score, decision, top_reasons, model_version)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            decided_at,
            json.dumps(applicant),  # a dictionary is saved as text
            result["default_probability"],
            result["credit_score"],
            result["decision"],
            json.dumps(result["top_reasons"]),
            config.MODEL_VERSION,
        ),
    )
    connection.commit()
    decision_number = cursor.lastrowid  # the id SQLite gave to the new row
    connection.close()
    return decision_number


def row_to_dictionary(row):
    """Turn one database row into a dictionary."""
    decision = dict(row)
    # Turn the saved text back into a dictionary and a list
    decision["applicant"] = json.loads(decision["applicant"])
    decision["top_reasons"] = json.loads(decision["top_reasons"])
    return decision


def get_recent_decisions(number_of_decisions=10):
    """Return the latest decisions, newest first."""
    connection = open_database()
    connection.row_factory = sqlite3.Row  # gives the column names with the values
    rows = connection.execute(
        "SELECT * FROM decisions ORDER BY id DESC LIMIT ?", (number_of_decisions,)
    ).fetchall()
    connection.close()

    return [row_to_dictionary(row) for row in rows]


def get_decision(decision_number):
    """Return one decision, or None if the number does not exist."""
    connection = open_database()
    connection.row_factory = sqlite3.Row
    row = connection.execute("SELECT * FROM decisions WHERE id = ?", (decision_number,)).fetchone()
    connection.close()

    if row is None:
        return None
    return row_to_dictionary(row)
