
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Load original baseline predictions
df = pd.read_csv(
    RESULTS / "baseline_test_predictions.csv"
)

if df["SEQN"].duplicated().any():
    raise ValueError("Duplicate baseline participant IDs.")

if len(df) != 3396:
    raise ValueError("Unexpected number of test participants.")


# Safely combine predictions using participant IDs
def add_predictions(filename, prediction_columns):

    additional = pd.read_csv(RESULTS / filename)

    if additional["SEQN"].duplicated().any():
        raise ValueError(f"Duplicate SEQN in {filename}")

    if set(df["SEQN"]) != set(additional["SEQN"]):
        raise ValueError(f"Participant mismatch in {filename}")

    aligned = additional.set_index("SEQN").loc[
        df["SEQN"]
    ].reset_index()

    # Verify outcomes and demographic information
    for column in [
        "Actual_CVD",
        "RIAGENDR",
        "RIDRETH3",
    ]:
        if not np.array_equal(
            df[column].to_numpy(),
            aligned[column].to_numpy(),
            equal_nan=True,
        ):
            raise ValueError(
                f"{column} mismatch in {filename}"
            )

    for column in prediction_columns:
        df[column] = aligned[column].to_numpy()

    print(f"Verified: {filename}")


add_predictions(
    "reweighted_test_predictions.csv",
    [
        "Reweighted_Prediction",
        "Reweighted_Probability",
    ],
)

add_predictions(
    "resampled_test_predictions.csv",
    [
        "Resampled_Prediction",
        "Resampled_Probability",
    ],
)

add_predictions(
    "no_sensitive_test_predictions.csv",
    [
        "LogisticRegression_NoSensitive_Prediction",
        "LogisticRegression_NoSensitive_Probability",
        "RandomForest_NoSensitive_Prediction",
        "RandomForest_NoSensitive_Probability",
    ],
)


# NHANES demographic labels
SEX_LABELS = {
    1: "Male",
    2: "Female",
}

RACE_LABELS = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other / Multiracial",
}

df["Sex"] = df["RIAGENDR"].map(SEX_LABELS)
df["Race"] = df["RIDRETH3"].map(RACE_LABELS)

if df[["Sex", "Race"]].isna().any().any():
    raise ValueError("Missing or unknown demographic labels.")


# All six research models
MODELS = {
    "Logistic Regression":
        "LogisticRegression_Prediction",

    "Random Forest":
        "RandomForest_Prediction",

    "Reweighted Logistic Regression":
        "Reweighted_Prediction",

    "Resampled Logistic Regression":
        "Resampled_Prediction",

    "Logistic Regression Without Sensitive Attributes":
        "LogisticRegression_NoSensitive_Prediction",

    "Random Forest Without Sensitive Attributes":
        "RandomForest_NoSensitive_Prediction",
}


def calculate_group_metrics(
    data,
    group_column,
    prediction_column,
):

    rows = []

    for group, subset in data.groupby(group_column):

        tn, fp, fn, tp = confusion_matrix(
            subset["Actual_CVD"],
            subset[prediction_column],
            labels=[0, 1],
        ).ravel()

        positive_cases = tp + fn
        negative_cases = tn + fp

        tpr = (
            tp / positive_cases
            if positive_cases > 0
            else np.nan
        )

        fpr = (
            fp / negative_cases
            if negative_cases > 0
            else np.nan
        )

        rows.append({
            "Group": group,
            "Participants": len(subset),
            "CVD_Cases": int(positive_cases),
            "Non_CVD_Cases": int(negative_cases),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "TPR": tpr,
            "FPR": fpr,
        })

    return pd.DataFrame(rows)


def calculate_gap(summary, metric):

    valid = summary.dropna(subset=[metric])

    if len(valid) < 2:
        return np.nan, None, None

    highest = valid.loc[valid[metric].idxmax()]
    lowest = valid.loc[valid[metric].idxmin()]

    gap = highest[metric] - lowest[metric]

    return gap, highest["Group"], lowest["Group"]


all_results = []
gap_results = []

# Verify binary outcomes
if not df["Actual_CVD"].isin([0, 1]).all():
    raise ValueError("Invalid CVD outcomes.")


# Evaluate every model
for model_name, prediction_column in MODELS.items():

    if not df[prediction_column].isin([0, 1]).all():
        raise ValueError(
            f"Invalid predictions for {model_name}"
        )

    for category in ["Sex", "Race"]:

        summary = calculate_group_metrics(
            df,
            category,
            prediction_column,
        )

        # Verify subgroup counts
        if summary["Participants"].sum() != len(df):
            raise ValueError("Subgroup participant mismatch.")

        if summary["CVD_Cases"].sum() != df["Actual_CVD"].sum():
            raise ValueError("Subgroup CVD count mismatch.")

        tpr_gap, tpr_highest, tpr_lowest = (
            calculate_gap(summary, "TPR")
        )

        fpr_gap, fpr_highest, fpr_lowest = (
            calculate_gap(summary, "FPR")
        )

        summary["Model"] = model_name
        summary["Category"] = category

        all_results.append(summary)

        gap_results.append({
            "Model": model_name,
            "Category": category,
            "TPR_Gap": tpr_gap,
            "FPR_Gap": fpr_gap,
            "Highest_TPR_Group": tpr_highest,
            "Lowest_TPR_Group": tpr_lowest,
            "Highest_FPR_Group": fpr_highest,
            "Lowest_FPR_Group": fpr_lowest,
        })

        print("\n" + "=" * 70)
        print(f"{model_name} - {category}")
        print("=" * 70)

        display_columns = [
            "Group",
            "Participants",
            "CVD_Cases",
            "Non_CVD_Cases",
            "TPR",
            "FPR",
        ]

        print(
            summary[display_columns]
            .round(4)
            .to_string(index=False)
        )

        print(f"\nTPR gap: {tpr_gap:.4f}")
        print(f"Highest TPR group: {tpr_highest}")
        print(f"Lowest TPR group: {tpr_lowest}")

        print(f"\nFPR gap: {fpr_gap:.4f}")
        print(f"Highest FPR group: {fpr_highest}")
        print(f"Lowest FPR group: {fpr_lowest}")


# Combine subgroup results
fairness_df = pd.concat(
    all_results,
    ignore_index=True,
)

fairness_df = fairness_df[
    [
        "Model",
        "Category",
        "Group",
        "Participants",
        "CVD_Cases",
        "Non_CVD_Cases",
        "TP",
        "FP",
        "TN",
        "FN",
        "TPR",
        "FPR",
    ]
]

gaps_df = pd.DataFrame(gap_results)


# Save detailed subgroup results
fairness_df.to_csv(
    RESULTS / "all_models_subgroup_fairness.csv",
    index=False,
)

# Save fairness gap comparisons
gaps_df.to_csv(
    RESULTS / "all_models_fairness_gaps.csv",
    index=False,
)

# Save combined predictions for later analysis
df.to_csv(
    RESULTS / "all_models_test_predictions.csv",
    index=False,
)


# Compare each model against its corresponding baseline
comparison_rows = []

for _, row in gaps_df.iterrows():

    model_name = row["Model"]

    reference_model = (
        "Random Forest"
        if model_name.startswith("Random Forest")
        else "Logistic Regression"
    )

    baseline = gaps_df[
        (gaps_df["Model"] == reference_model)
        & (gaps_df["Category"] == row["Category"])
    ].iloc[0]

    comparison_rows.append({
        "Model": model_name,
        "Reference_Model": reference_model,
        "Category": row["Category"],
        "Baseline_TPR_Gap": baseline["TPR_Gap"],
        "Model_TPR_Gap": row["TPR_Gap"],
        "TPR_Gap_Reduction": (
            baseline["TPR_Gap"] - row["TPR_Gap"]
        ),
        "Baseline_FPR_Gap": baseline["FPR_Gap"],
        "Model_FPR_Gap": row["FPR_Gap"],
        "FPR_Gap_Reduction": (
            baseline["FPR_Gap"] - row["FPR_Gap"]
        ),
    })

comparison_df = pd.DataFrame(comparison_rows)

comparison_df.to_csv(
    RESULTS / "all_models_fairness_improvements.csv",
    index=False,
)


print("\n" + "=" * 70)
print("FINAL FAIRNESS GAP COMPARISON")
print("=" * 70)

print(
    gaps_df[
        [
            "Model",
            "Category",
            "TPR_Gap",
            "FPR_Gap",
        ]
    ]
    .round(4)
    .to_string(index=False)
)

print("\nVERIFICATION")
print("Models evaluated:", len(MODELS))
print("Test participants:", len(df))
print("Unique SEQN:", df["SEQN"].nunique())
print("Positive CVD cases:", int(df["Actual_CVD"].sum()))
print("Subgroup result rows:", len(fairness_df))
print("Fairness gap rows:", len(gaps_df))

print("\nFairness evaluation completed successfully.")

print("\nNEW FILES SAVED:")
print("results/all_models_subgroup_fairness.csv")
print("results/all_models_fairness_gaps.csv")
print("results/all_models_test_predictions.csv")
print("results/all_models_fairness_improvements.csv")
