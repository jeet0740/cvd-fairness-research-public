
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "processed"
    / "nhanes_2013_2018_prepared.csv"
)

RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42

# Numerical predictors remain unchanged
NUMERIC_FEATURES = [
    "RIDAGEYR",
    "BMXBMI",
    "Systolic_BP",
    "Diastolic_BP",
    "LBXTC",
    "LBDHDD",
]

# Exclude sex and race from model predictors
CATEGORICAL_FEATURES = [
    "Diabetes",
    "Smoking_Status",
]


def make_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
    ])


def evaluate_model(name, y_test, predictions, probabilities):

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y_test, probabilities),
    }


def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load the original prepared dataset
    df = pd.read_csv(DATA_PATH)

    # Exclude unknown CVD outcomes
    df = df.dropna(subset=["CVD_History"]).copy()

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = df[features].copy()
    y = df["CVD_History"].astype(int)

    # Retain demographic information for fairness evaluation
    metadata = df[
        ["SEQN", "Survey_Cycle", "RIAGENDR", "RIDRETH3"]
    ].copy()

    # Reproduce the original train/test split
    X_train, X_test, y_train, y_test, meta_train, meta_test = (
        train_test_split(
            X,
            y,
            metadata,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    # Verify the original test participants and outcomes
    original = pd.read_csv(
        RESULTS_DIR / "baseline_test_predictions.csv"
    )

    if not np.array_equal(
        original["SEQN"].to_numpy(),
        meta_test["SEQN"].to_numpy(),
    ):
        raise ValueError("Original test participants do not match.")

    if not np.array_equal(
        original["Actual_CVD"].to_numpy(),
        y_test.to_numpy(),
    ):
        raise ValueError("Original test outcomes do not match.")

    # Verify sensitive attributes are excluded from predictors
    assert "RIAGENDR" not in X_train.columns
    assert "RIDRETH3" not in X_train.columns

    print("\nMODEL FEATURES")
    print(features)

    print("\nTraining participants:", len(X_train))
    print("Testing participants:", len(X_test))
    print("Training CVD cases:", int(y_train.sum()))
    print("Testing CVD cases:", int(y_test.sum()))
    print("Number of predictor variables:", len(features))

    # Preserve original model configurations
    models = {
        "Logistic Regression Without Sensitive Attributes":
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),

        "Random Forest Without Sensitive Attributes":
            RandomForestClassifier(
                n_estimators=200,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
    }

    results = []

    test_predictions = meta_test.copy()
    test_predictions["Actual_CVD"] = y_test.to_numpy()

    for name, classifier in models.items():

        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", classifier),
        ])

        # Preprocessing is fitted on training data only
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = evaluate_model(
            name,
            y_test,
            predictions,
            probabilities,
        )

        results.append(metrics)

        prefix = (
            "LogisticRegression_NoSensitive"
            if name.startswith("Logistic Regression")
            else "RandomForest_NoSensitive"
        )

        test_predictions[f"{prefix}_Prediction"] = predictions

        test_predictions[f"{prefix}_Probability"] = probabilities

        print(f"{name} completed.")

    results_df = pd.DataFrame(results)

    # Verify participant IDs
    if test_predictions["SEQN"].duplicated().any():
        raise ValueError("Duplicate SEQN in test predictions.")

    # Save new results separately
    results_df.to_csv(
        RESULTS_DIR / "no_sensitive_model_metrics.csv",
        index=False,
    )

    test_predictions.to_csv(
        RESULTS_DIR / "no_sensitive_test_predictions.csv",
        index=False,
    )

    print("\nMODELS WITHOUT SENSITIVE ATTRIBUTES")
    print(results_df.round(4).to_string(index=False))

    print("\nVERIFICATION")
    print("Sex excluded from predictors: YES")
    print("Race excluded from predictors: YES")
    print("Demographic metadata preserved: YES")
    print("Original test participants match: YES")
    print("Original test outcomes match: YES")
    print("Unique test SEQN:", test_predictions["SEQN"].nunique())

    print("\nNew model results saved successfully.")


if __name__ == "__main__":
    main()
