 """Train the final model and save it. Run with: python -m src.train"""

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src import config
from src.data import clean_data, load_data, prepare_features


def train_model(features, target):
    """Train the model and return everything needed to score a new applicant."""
    medians = features.median()

    model = RandomForestClassifier(random_state=config.RANDOM_SEED)
    model.fit(features.fillna(medians), target)

    return {"model": model, "medians": medians, "columns": features.columns.tolist()}


def print_results(saved_model, features, target):
    """Print the main metrics on the test data."""
    features = features.fillna(saved_model["medians"])
    default_probability = saved_model["model"].predict_proba(features)[:, 1]
    predicted_default = default_probability >= 0.5

    print("Results on the test data")
    print(f"  ROC-AUC:   {roc_auc_score(target, default_probability):.3f}")
    print(f"  Recall:    {recall_score(target, predicted_default):.3f}")
    print(f"  Precision: {precision_score(target, predicted_default):.3f}")


def main():
    """Run all the training steps."""
    loans = clean_data(load_data())
    print("Loans after cleaning:", len(loans))

    features = prepare_features(loans)
    target = loans[config.TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=config.RANDOM_SEED
    )

    saved_model = train_model(X_train, y_train)
    print_results(saved_model, X_test, y_test)

    # Create the models folder if it does not exist yet, then save the model
    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(saved_model, config.MODEL_PATH, compress=3)
    print("Model saved to:", config.MODEL_PATH)


if __name__ == "__main__":
    main()
