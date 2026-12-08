
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix

# Project directories
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Load baseline predictions
df = pd.read_csv(
    RESULTS / "baseline_test_predictions.csv"
)

# Load reweighted model predictions
reweighted = pd.read_csv(
    RESULTS / "reweighted_test_predictions.csv"
)

# Verify that both files contain the same test participants
if len(df) != len(reweighted):
    raise ValueError("Prediction files have different numbers of rows.")

for column in ["RIAGENDR", "RIDRETH3", "Actual_CVD"]:
    if not df[column].reset_index(drop=True).equals(
        reweighted[column].reset_index(drop=True)
    ):
        raise ValueError(
            f"Test rows do not match for column: {column}"
        )

# Add reweighted predictions
df["Reweighted_Prediction"] = (
    reweighted["Reweighted_Prediction"].to_numpy()
)

# Demographic labels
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

df["Sex"] = df["RIAGENDR"].map(SEX_LABELS)
df["Race"] = df["RIDRETH3"].map(RACE_LABELS)

# Models to evaluate
MODELS = {
    "Logistic Regression": "LogisticRegression_Prediction",
    "Random Forest": "RandomForest_Prediction",
    "Reweighted Logistic Regression": "Reweighted_Prediction"
}


def calculate_group_metrics(data, group_column, prediction_column):
    rows = []

    for group, subset in data.groupby(group_column):
        tn, fp, fn, tp = confusion_matrix(
            subset["Actual_CVD"],
            subset[prediction_column],
            labels=[0, 1]
        ).ravel()

        # True Positive Rate (Recall)
        tpr = (
            tp / (tp + fn)
            if (tp + fn) > 0
            else float("nan")
        )

        # False Positive Rate
        fpr = (
            fp / (fp + tn)
            if (fp + tn) > 0
            else float("nan")
        )

        rows.append({
            "Group": group,
            "Participants": len(subset),
            "CVD_Cases": int(tp + fn),
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn),
            "TPR": tpr,
            "FPR": fpr
        })

    return pd.DataFrame(rows)


all_results = []
gap_results = []

# Evaluate all three models
for model_name, prediction_column in MODELS.items():

    for category in ["Sex", "Race"]:

        summary = calculate_group_metrics(
            df,
            category,
            prediction_column
        )

        print(f"\n{model_name} - {category}")

        display_columns = [
            "Group", "Participants", "CVD_Cases",
            "TPR", "FPR"
        ]

        print(
            summary[display_columns]
            .round(4)
            .to_string(index=False)
        )

        valid_tpr = summary["TPR"].dropna()
        valid_fpr = summary["FPR"].dropna()

        tpr_gap = (
            valid_tpr.max() - valid_tpr.min()
            if len(valid_tpr) >= 2
            else float("nan")
        )

        fpr_gap = (
            valid_fpr.max() - valid_fpr.min()
            if len(valid_fpr) >= 2
            else float("nan")
        )

        print(f"Equal opportunity (TPR) gap: {tpr_gap:.4f}")
        print(f"FPR gap: {fpr_gap:.4f}")

        summary["Model"] = model_name
        summary["Category"] = category

        all_results.append(summary)

        gap_results.append({
            "Model": model_name,
            "Category": category,
            "TPR_Gap": tpr_gap,
            "FPR_Gap": fpr_gap
        })


# Save group-level fairness metrics
fairness_df = pd.concat(
    all_results,
    ignore_index=True
)

fairness_df.to_csv(
    RESULTS / "fairness_comparison_metrics.csv",
    index=False
)

# Save overall fairness gap comparison
gaps_df = pd.DataFrame(gap_results)

gaps_df.to_csv(
    RESULTS / "fairness_gap_comparison.csv",
    index=False
)

print("\n===================================")
print("FAIRNESS GAP COMPARISON")
print("===================================")

print(
    gaps_df.round(4).to_string(index=False)
)

print("\nFairness evaluation completed!")
print("Saved results/fairness_comparison_metrics.csv")
print("Saved results/fairness_gap_comparison.csv")
    