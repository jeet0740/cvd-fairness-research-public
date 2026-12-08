
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# Load predictions from the same held-out test set
baseline = pd.read_csv(
    RESULTS / "baseline_test_predictions.csv"
)

reweighted = pd.read_csv(
    RESULTS / "reweighted_test_predictions.csv"
)

# Check that rows represent the same participants
if len(baseline) != len(reweighted):
    raise ValueError("Test datasets have different lengths.")

for col in ["RIAGENDR", "RIDRETH3", "Actual_CVD"]:
    if not baseline[col].reset_index(drop=True).equals(
        reweighted[col].reset_index(drop=True)
    ):
        raise ValueError(f"Test datasets differ in {col}.")

df = baseline.copy()
df["Reweighted_Prediction"] = (
    reweighted["Reweighted_Prediction"].to_numpy()
)

MODELS = {
    "Baseline Logistic Regression": "LogisticRegression_Prediction",
    "Reweighted Logistic Regression": "Reweighted_Prediction"
}

GROUPS = {
    "Sex": "RIAGENDR",
    "Race/Ethnicity": "RIDRETH3"
}

N_BOOTSTRAPS = 2000
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)


def calculate_gap(data, group_col, pred_col, rate):
    rates = []

    for _, group in data.groupby(group_col):
        actual = group["Actual_CVD"].to_numpy()
        predicted = group[pred_col].to_numpy()

        if rate == "TPR":
            eligible = actual == 1
        else:
            eligible = actual == 0

        if eligible.sum() == 0:
            return np.nan

        rates.append(
            np.mean(predicted[eligible] == 1)
        )

    if len(rates) < 2:
        return np.nan

    return max(rates) - min(rates)


def bootstrap_by_group(data, group_col):
    # Resample within demographic groups to preserve group sizes
    sampled_indices = []

    for _, group in data.groupby(group_col):
        indices = group.index.to_numpy()

        sampled_indices.extend(
            rng.choice(
                indices,
                size=len(indices),
                replace=True
            )
        )

    return data.loc[sampled_indices]


results = []

for category, group_col in GROUPS.items():

    print(f"\nValidating fairness for {category}...")

    for rate in ["TPR", "FPR"]:

        original = {
            name: calculate_gap(
                df, group_col, pred_col, rate
            )
            for name, pred_col in MODELS.items()
        }

        bootstraps = {
            name: [] for name in MODELS
        }

        improvements = []

        for _ in range(N_BOOTSTRAPS):
            sample = bootstrap_by_group(df, group_col)

            gaps = {
                name: calculate_gap(
                    sample, group_col, pred_col, rate
                )
                for name, pred_col in MODELS.items()
            }

            for name, gap in gaps.items():
                bootstraps[name].append(gap)

            improvements.append(
                gaps["Baseline Logistic Regression"]
                - gaps["Reweighted Logistic Regression"]
            )

        for name in MODELS:
            values = np.array(bootstraps[name])
            values = values[np.isfinite(values)]

            lower, upper = np.percentile(
                values, [2.5, 97.5]
            )

            results.append({
                "Category": category,
                "Metric": rate,
                "Model": name,
                "Estimate": original[name],
                "CI_Lower": lower,
                "CI_Upper": upper
            })

        improvement_values = np.array(improvements)
        improvement_values = improvement_values[
            np.isfinite(improvement_values)
        ]

        lower, upper = np.percentile(
            improvement_values, [2.5, 97.5]
        )

        results.append({
            "Category": category,
            "Metric": rate,
            "Model": "Improvement (Baseline - Reweighted)",
            "Estimate": (
                original["Baseline Logistic Regression"]
                - original["Reweighted Logistic Regression"]
            ),
            "CI_Lower": lower,
            "CI_Upper": upper
        })


results_df = pd.DataFrame(results)

output_path = RESULTS / "fairness_bootstrap_confidence_intervals.csv"
results_df.to_csv(output_path, index=False)

print("\n====================================")
print("95% BOOTSTRAP CONFIDENCE INTERVALS")
print("====================================")

print(
    results_df.round(4).to_string(index=False)
)

print(f"\nSaved results to {output_path}")
