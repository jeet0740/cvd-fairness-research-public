
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "nhanes_2013_2018_prepared.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

RANDOM_STATE = 42

# Load the prepared NHANES dataset
df = pd.read_csv(DATA)

# Exclude participants with unknown CVD history
df = df.dropna(subset=["CVD_History"]).copy()

# Predictor variables
numeric_features = [
    "RIDAGEYR",
    "BMXBMI",
    "Systolic_BP",
    "Diastolic_BP",
    "LBXTC",
    "LBDHDD",
]

categorical_features = [
    "RIAGENDR",
    "RIDRETH3",
    "Diabetes",
    "Smoking_Status",
]

features = numeric_features + categorical_features

X = df[features].copy()
y = df["CVD_History"].astype(int)

# Keep participant IDs for reproducible evaluation
metadata = df[["SEQN", "RIAGENDR", "RIDRETH3"]].copy()

# Reproduce the baseline train/test split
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

# Calculate intersectional fairness weights
# using training data only
groups = (
    X_train["RIAGENDR"].astype(str)
    + "_"
    + X_train["RIDRETH3"].astype(str)
)

weight_df = pd.DataFrame({
    "group": groups.to_numpy(),
    "outcome": y_train.to_numpy(),
})

n = len(weight_df)

group_counts = weight_df["group"].value_counts()
outcome_counts = weight_df["outcome"].value_counts()
joint_counts = weight_df.groupby(["group", "outcome"]).size()

sample_weights = np.array([
    (group_counts[g] * outcome_counts[o])
    / (n * joint_counts.loc[(g, o)])
    for g, o in zip(
        weight_df["group"],
        weight_df["outcome"],
    )
])

# Numerical preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Categorical preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_transformer, numeric_features),
    ("categorical", categorical_transformer, categorical_features),
])

# Fairness-aware Logistic Regression
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )),
])

# Train with intersectional fairness weights
model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights,
)

# Evaluate on the held-out test set
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

metrics = {
    "Model": "Reweighted Logistic Regression",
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

# Save model performance
pd.DataFrame([metrics]).to_csv(
    RESULTS / "reweighted_model_metrics.csv",
    index=False,
)

# Save predictions with participant IDs
output = meta_test.copy()

output["Actual_CVD"] = y_test.to_numpy()
output["Reweighted_Prediction"] = predictions
output["Reweighted_Probability"] = probabilities

# Verify unique participant IDs
if output["SEQN"].duplicated().any():
    raise ValueError("Duplicate SEQN in test predictions.")

output.to_csv(
    RESULTS / "reweighted_test_predictions.csv",
    index=False,
)

print("\nREWEIGHTED LOGISTIC REGRESSION RESULTS")
print(
    pd.DataFrame([metrics])
    .round(4)
    .to_string(index=False)
)

print("\nTesting participants:", len(output))
print("Unique SEQN:", output["SEQN"].nunique())
print("\nSaved reweighted model metrics and predictions.")
