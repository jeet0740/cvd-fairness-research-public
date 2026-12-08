
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Project directories
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed" / "nhanes_2013_2018_prepared.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Load prepared NHANES data
df = pd.read_csv(DATA)

# Combine three 2-year NHANES cycles into six-year weights
df["WTMEC6YR"] = df["WTMEC2YR"] / 3.0

# Exclude unknown CVD history and effectively zero weights
analysis = df[
    df["CVD_History"].notna()
    & np.isfinite(df["WTMEC6YR"])
    & (df["WTMEC6YR"] > 1e-10)
].copy()

print("NHANES SURVEY WEIGHT SUMMARY")
print("----------------------------")
print("Total prepared participants:", len(df))
print("Participants in weighted analysis:", len(analysis))
print("Excluded from weighted analysis:", len(df) - len(analysis))

# Weighted prevalence by demographic group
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

analysis["Sex"] = analysis["RIAGENDR"].map(SEX_LABELS)
analysis["Race"] = analysis["RIDRETH3"].map(RACE_LABELS)


def weighted_prevalence(group):
    return np.average(
        group["CVD_History"],
        weights=group["WTMEC6YR"]
    )


prevalence_rows = []

for category in ["Sex", "Race"]:
    for group_name, subset in analysis.groupby(category):
        prevalence_rows.append({
            "Category": category,
            "Group": group_name,
            "Participants": len(subset),
            "Weighted_CVD_Prevalence": weighted_prevalence(subset)
        })

prevalence_df = pd.DataFrame(prevalence_rows)

prevalence_df.to_csv(
    RESULTS / "survey_weighted_cvd_prevalence.csv",
    index=False
)

print("\nSURVEY-WEIGHTED CVD HISTORY PREVALENCE")
print(prevalence_df.round(4).to_string(index=False))

# Load predictions from existing test set
baseline = pd.read_csv(
    RESULTS / "baseline_test_predictions.csv"
)

reweighted = pd.read_csv(
    RESULTS / "reweighted_test_predictions.csv"
)

# Verify prediction row alignment
if len(baseline) != len(reweighted):
    raise ValueError("Prediction files have different lengths.")

for col in ["RIAGENDR", "RIDRETH3", "Actual_CVD"]:
    if not baseline[col].reset_index(drop=True).equals(
        reweighted[col].reset_index(drop=True)
    ):
        raise ValueError(f"Prediction rows differ: {col}")

baseline["Reweighted_Prediction"] = (
    reweighted["Reweighted_Prediction"].to_numpy()
)
baseline["Reweighted_Probability"] = (
    reweighted["Reweighted_Probability"].to_numpy()
)

# Match test participants to their survey weights
# Prefer SEQN if available in prediction file
if "SEQN" in baseline.columns:
    test = baseline.merge(
        analysis[["SEQN", "WTMEC6YR"]],
        on="SEQN",
        how="inner",
        validate="one_to_one"
    )
else:
    raise ValueError(
        "SEQN is missing from baseline predictions. "
        "We must update train_models.py to save participant IDs "
        "before performing weighted model evaluation."
    )

MODELS = {
    "Baseline Logistic Regression": (
        "LogisticRegression_Prediction",
        "LogisticRegression_Probability"
    ),
    "Reweighted Logistic Regression": (
        "Reweighted_Prediction",
        "Reweighted_Probability"
    )
}

weighted_results = []

for model_name, (pred_col, prob_col) in MODELS.items():
    y = test["Actual_CVD"].to_numpy()
    pred = test[pred_col].to_numpy()
    prob = test[prob_col].to_numpy()
    weights = test["WTMEC6YR"].to_numpy()

    accuracy = np.average(
        pred == y,
        weights=weights
    )

    positive = y == 1
    negative = y == 0

    recall = np.average(
        pred[positive] == 1,
        weights=weights[positive]
    )

    fpr = np.average(
        pred[negative] == 1,
        weights=weights[negative]
    )

    auc = roc_auc_score(
        y, prob, sample_weight=weights
    )

    weighted_results.append({
        "Model": model_name,
        "Weighted_Accuracy": accuracy,
        "Weighted_Recall": recall,
        "Weighted_FPR": fpr,
        "Weighted_ROC_AUC": auc
    })

weighted_df = pd.DataFrame(weighted_results)

weighted_df.to_csv(
    RESULTS / "survey_weighted_model_metrics.csv",
    index=False
)

print("\nSURVEY-WEIGHTED MODEL PERFORMANCE")
print(weighted_df.round(4).to_string(index=False))

print("\nSurvey-weight analysis completed!")
print("Saved results/survey_weighted_cvd_prevalence.csv")
print("Saved results/survey_weighted_model_metrics.csv")

