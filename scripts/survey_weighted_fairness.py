
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "nhanes_2013_2018_prepared.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Load the existing test predictions
baseline = pd.read_csv(RESULTS / "baseline_test_predictions.csv")
reweighted = pd.read_csv(RESULTS / "reweighted_test_predictions.csv")
nhanes = pd.read_csv(DATA)

# Ensure that the prediction files contain matching participants
if "SEQN" not in baseline or "SEQN" not in reweighted:
    raise ValueError("Both prediction files must contain SEQN.")

if baseline["SEQN"].duplicated().any():
    raise ValueError("Duplicate participant IDs in baseline predictions.")

if reweighted["SEQN"].duplicated().any():
    raise ValueError("Duplicate participant IDs in reweighted predictions.")

# Join by participant ID, rather than assuming identical row order
reweighted_cols = reweighted[
    ["SEQN", "Actual_CVD", "Reweighted_Prediction"]
].rename(columns={"Actual_CVD": "Reweighted_Actual_CVD"})

test = baseline.merge(
    reweighted_cols,
    on="SEQN",
    how="inner",
    validate="one_to_one"
)

if len(test) != len(baseline) or len(test) != len(reweighted):
    raise ValueError("Participant IDs do not match across prediction files.")

if not (test["Actual_CVD"] == test["Reweighted_Actual_CVD"]).all():
    raise ValueError("Actual CVD labels do not match.")

# Add survey weights and demographics from prepared data
test = test.merge(
    nhanes[["SEQN", "WTMEC2YR", "RIAGENDR", "RIDRETH3"]],
    on="SEQN",
    how="left",
    validate="one_to_one",
    suffixes=("", "_NHANES")
)

# Verify that the demographic information is consistent
for column in ["RIAGENDR", "RIDRETH3"]:
    original = f"{column}_NHANES"
    if original in test.columns:
        if not (
            test[column].fillna(-999) ==
            test[original].fillna(-999)
        ).all():
            raise ValueError(f"Demographic mismatch: {column}")

# Calculate six-year examination weights
test["WTMEC6YR"] = test["WTMEC2YR"] / 3.0

# Keep participants with usable survey weights
test = test[
    np.isfinite(test["WTMEC6YR"])
    & (test["WTMEC6YR"] > 1e-10)
].copy()

print("SURVEY-WEIGHTED FAIRNESS ANALYSIS")
print("--------------------------------")
print("Eligible test participants:", len(test))

SEX_LABELS = {
    1: "Male",
    2: "Female"
}

RACE_LABELS = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other / Multiracial"
}

test["Sex"] = test["RIAGENDR"].map(SEX_LABELS)
test["Race/Ethnicity"] = test["RIDRETH3"].map(RACE_LABELS)

MODELS = {
    "Baseline Logistic Regression": "LogisticRegression_Prediction",
    "Reweighted Logistic Regression": "Reweighted_Prediction"
}


def weighted_rate(subset, prediction_column, actual_value):
    selected = subset[subset["Actual_CVD"] == actual_value]

    if selected.empty:
        return np.nan

    weights = selected["WTMEC6YR"].to_numpy()
    predictions = selected[prediction_column].to_numpy()

    if weights.sum() <= 0:
        return np.nan

    return np.average(predictions == 1, weights=weights)


group_rows = []
gap_rows = []

for category in ["Sex", "Race/Ethnicity"]:
    for model_name, prediction_column in MODELS.items():
        category_rows = []

        for group_name, subset in test.groupby(category):
            tpr = weighted_rate(subset, prediction_column, 1)
            fpr = weighted_rate(subset, prediction_column, 0)

            row = {
                "Category": category,
                "Group": group_name,
                "Model": model_name,
                "Participants": len(subset),
                "CVD_Positive": int((subset["Actual_CVD"] == 1).sum()),
                "Weighted_TPR": tpr,
                "Weighted_FPR": fpr
            }

            group_rows.append(row)
            category_rows.append(row)

        valid_tpr = [
            row["Weighted_TPR"]
            for row in category_rows
            if np.isfinite(row["Weighted_TPR"])
        ]
        valid_fpr = [
            row["Weighted_FPR"]
            for row in category_rows
            if np.isfinite(row["Weighted_FPR"])
        ]

        gap_rows.append({
            "Category": category,
            "Model": model_name,
            "Weighted_TPR_Gap": (
                max(valid_tpr) - min(valid_tpr)
                if len(valid_tpr) >= 2 else np.nan
            ),
            "Weighted_FPR_Gap": (
                max(valid_fpr) - min(valid_fpr)
                if len(valid_fpr) >= 2 else np.nan
            )
        })

group_df = pd.DataFrame(group_rows)
gap_df = pd.DataFrame(gap_rows)

group_df.to_csv(
    RESULTS / "survey_weighted_fairness_by_group.csv",
    index=False
)

gap_df.to_csv(
    RESULTS / "survey_weighted_fairness_gaps.csv",
    index=False
)

print("\nWEIGHTED FAIRNESS GAPS")
print(gap_df.round(4).to_string(index=False))

print("\nWEIGHTED FAIRNESS BY DEMOGRAPHIC GROUP")
print(group_df.round(4).to_string(index=False))

print("\nSaved:")
print("results/survey_weighted_fairness_by_group.csv")
print("results/survey_weighted_fairness_gaps.csv")

