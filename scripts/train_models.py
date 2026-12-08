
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
DATA_PATH = ROOT / "data" / "processed" / "nhanes_2013_2018_prepared.csv"
RESULTS_DIR = ROOT / "results"

RANDOM_STATE = 42

# Health and demographic predictors
NUMERIC_FEATURES = [
    "RIDAGEYR",
    "BMXBMI",
    "Systolic_BP",
    "Diastolic_BP",
    "LBXTC",
    "LBDHDD",
]

CATEGORICAL_FEATURES = [
    "RIAGENDR",
    "RIDRETH3",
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


def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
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

    return metrics


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    # Exclude participants without a known CVD outcome
    df = df.dropna(subset=["CVD_History"]).copy()

    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = df[features].copy()
    y = df["CVD_History"].astype(int)

    # Preserve participant metadata for later fairness evaluation
    metadata = df[
        ["SEQN", "Survey_Cycle", "RIAGENDR", "RIDRETH3"]
    ].copy()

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

    print("Training participants:", len(X_train))
    print("Testing participants:", len(X_test))
    print("Training CVD cases:", int(y_train.sum()))
    print("Testing CVD cases:", int(y_test.sum()))

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = []
    test_predictions = meta_test.copy()
    test_predictions["Actual_CVD"] = y_test

    for name, classifier in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("preprocessor", make_preprocessor()),
            ("classifier", classifier),
        ])

        pipeline.fit(X_train, y_train)

        metrics = evaluate_model(
            name, pipeline, X_test, y_test
        )
        results.append(metrics)

        prefix = (
            "LogisticRegression"
            if name == "Logistic Regression"
            else "RandomForest"
        )

        test_predictions[f"{prefix}_Prediction"] = (
            pipeline.predict(X_test)
        )
        test_predictions[f"{prefix}_Probability"] = (
            pipeline.predict_proba(X_test)[:, 1]
        )

        print(f"{name} completed.")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULTS_DIR / "baseline_model_metrics.csv",
        index=False,
    )

    test_predictions.to_csv(
        RESULTS_DIR / "baseline_test_predictions.csv",
        index=False,
    )

    print("\nBASELINE MODEL RESULTS")
    print(results_df.round(4).to_string(index=False))

    print("\nResults saved in the results folder.")


if __name__ == "__main__":
    main()
