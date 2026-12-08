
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

# Load prepared NHANES data
df = pd.read_csv(DATA)
df = df.dropna(subset=["CVD_History"]).copy()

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

metadata = df[["SEQN", "RIAGENDR", "RIDRETH3"]].copy()

# Reproduce the original training and testing split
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

# Verify test participants against the existing experiment
previous = pd.read_csv(
    RESULTS / "reweighted_test_predictions.csv"
)

if not np.array_equal(
    previous["SEQN"].to_numpy(),
    meta_test["SEQN"].to_numpy(),
):
    raise ValueError("Test participants do not match.")

if not np.array_equal(
    previous["Actual_CVD"].to_numpy(),
    y_test.to_numpy(),
):
    raise ValueError("Test outcomes do not match.")

# Create intersectional demographic groups
groups = (
    X_train["RIAGENDR"].astype(str)
    + "_"
    + X_train["RIDRETH3"].astype(str)
)

sampling_df = pd.DataFrame({
    "group": groups.to_numpy(),
    "outcome": y_train.to_numpy(),
})

n = len(sampling_df)

group_counts = sampling_df["group"].value_counts()
outcome_counts = sampling_df["outcome"].value_counts()
joint_counts = sampling_df.groupby(
    ["group", "outcome"]
).size()

# Calculate intersectional sampling weights
sampling_weights = np.array([
    (group_counts[g] * outcome_counts[o])
    / (n * joint_counts.loc[(g, o)])
    for g, o in zip(
        sampling_df["group"],
        sampling_df["outcome"],
    )
])

sampling_probabilities = (
    sampling_weights / sampling_weights.sum()
)

# Resample training observations with replacement
rng = np.random.default_rng(RANDOM_STATE)

sampled_indices = rng.choice(
    np.arange(n),
    size=n,
    replace=True,
    p=sampling_probabilities,
)

y_resampled = y_train.iloc[sampled_indices]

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

# Fit preprocessing on original training data only
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

X_resampled = X_train_processed[sampled_indices]

# Train Logistic Regression on resampled data
model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced",
    random_state=RANDOM_STATE,
)

model.fit(X_resampled, y_resampled)

# Evaluate using the unchanged test dataset
predictions = model.predict(X_test_processed)
probabilities = model.predict_proba(X_test_processed)[:, 1]

metrics = {
    "Model": "Resampled Logistic Regression",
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
    RESULTS / "resampled_model_metrics.csv",
    index=False,
)

# Save test predictions
output = meta_test.copy()

output["Actual_CVD"] = y_test.to_numpy()
output["Resampled_Prediction"] = predictions
output["Resampled_Probability"] = probabilities

if output["SEQN"].duplicated().any():
    raise ValueError("Duplicate SEQN in test predictions.")

output.to_csv(
    RESULTS / "resampled_test_predictions.csv",
    index=False,
)

# Compare demographic and outcome distributions
before_counts = sampling_df.groupby(
    ["group", "outcome"]
).size().rename("Original_Count")

after_counts = sampling_df.iloc[
    sampled_indices
].groupby(
    ["group", "outcome"]
).size().rename("Resampled_Count")

distribution = pd.concat(
    [before_counts, after_counts],
    axis=1,
).fillna(0).astype(int).reset_index()

distribution.to_csv(
    RESULTS / "resampling_distribution.csv",
    index=False,
)

# Display experiment results
print("\nRESAMPLED LOGISTIC REGRESSION RESULTS")

print(
    pd.DataFrame([metrics])
    .round(4)
    .to_string(index=False)
)

print("\nTRAINING DISTRIBUTION BEFORE AND AFTER RESAMPLING")
print(distribution.to_string(index=False))

print("\nOriginal training participants:", len(X_train))
print("Resampled training observations:", len(sampled_indices))
print("Unique sampled participants:", len(np.unique(sampled_indices)))
print("Testing participants:", len(output))
print("Unique test SEQN:", output["SEQN"].nunique())
print("Original test participants match: YES")

print("\nSaved resampled model metrics and predictions.")
