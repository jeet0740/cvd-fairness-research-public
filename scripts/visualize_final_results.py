
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# Project folders
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "figures" / "final_results"
OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
})


def save_figure(filename):
    plt.tight_layout()
    path = OUTPUT / filename
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path.relative_to(ROOT)}")


# --------------------------------------------------
# Graph 1: Overall model performance
# --------------------------------------------------

baseline = pd.read_csv(RESULTS / "baseline_model_metrics.csv")
reweighted = pd.read_csv(RESULTS / "reweighted_model_metrics.csv")

performance = pd.concat([baseline, reweighted], ignore_index=True)

metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]

x = np.arange(len(metrics))
width = 0.24

fig, ax = plt.subplots(figsize=(11, 6))

colors = ["#64748b", "#0f766e", "#d97706"]

for i, (_, model) in enumerate(performance.iterrows()):
    values = model[metrics].astype(float).to_numpy() * 100

    ax.bar(
        x + (i - 1) * width,
        values,
        width,
        label=model["Model"],
        color=colors[i],
    )

ax.set_title("Overall Model Performance Comparison", fontweight="bold")
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 110)
ax.legend(fontsize=9)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

save_figure("01_model_performance.png")


# --------------------------------------------------
# Graph 2: Unweighted fairness gaps
# --------------------------------------------------

fairness = pd.read_csv(RESULTS / "fairness_gap_comparison.csv")

baseline_lr = fairness[
    fairness["Model"] == "Logistic Regression"
].copy()

reweighted_lr = fairness[
    fairness["Model"] == "Reweighted Logistic Regression"
].copy()

categories = ["Sex", "Race"]
gap_columns = ["TPR_Gap", "FPR_Gap"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, gap_column, title in zip(
    axes,
    gap_columns,
    ["True Positive Rate Gap", "False Positive Rate Gap"],
):
    before = [
        baseline_lr.loc[
            baseline_lr["Category"] == category, gap_column
        ].iloc[0] * 100
        for category in categories
    ]

    after = [
        reweighted_lr.loc[
            reweighted_lr["Category"] == category, gap_column
        ].iloc[0] * 100
        for category in categories
    ]

    positions = np.arange(len(categories))

    ax.bar(
        positions - 0.18,
        before,
        0.36,
        label="Baseline LR",
        color="#64748b",
    )

    ax.bar(
        positions + 0.18,
        after,
        0.36,
        label="Reweighted LR",
        color="#0f766e",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(["Sex", "Race/Ethnicity"])
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Gap (percentage points)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.suptitle("Unweighted Fairness Comparison", fontsize=15, fontweight="bold")
save_figure("02_unweighted_fairness.png")


# --------------------------------------------------
# Graph 3: Survey-weighted fairness gaps
# --------------------------------------------------

weighted = pd.read_csv(RESULTS / "survey_weighted_fairness_gaps.csv")

baseline_weighted = weighted[
    weighted["Model"] == "Baseline Logistic Regression"
].copy()

reweighted_weighted = weighted[
    weighted["Model"] == "Reweighted Logistic Regression"
].copy()

weighted_categories = ["Sex", "Race/Ethnicity"]
weighted_columns = ["Weighted_TPR_Gap", "Weighted_FPR_Gap"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, gap_column, title in zip(
    axes,
    weighted_columns,
    ["Weighted TPR Gap", "Weighted FPR Gap"],
):
    before = [
        baseline_weighted.loc[
            baseline_weighted["Category"] == category, gap_column
        ].iloc[0] * 100
        for category in weighted_categories
    ]

    after = [
        reweighted_weighted.loc[
            reweighted_weighted["Category"] == category, gap_column
        ].iloc[0] * 100
        for category in weighted_categories
    ]

    positions = np.arange(len(weighted_categories))

    ax.bar(
        positions - 0.18,
        before,
        0.36,
        label="Baseline LR",
        color="#64748b",
    )

    ax.bar(
        positions + 0.18,
        after,
        0.36,
        label="Reweighted LR",
        color="#0f766e",
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(["Sex", "Race/Ethnicity"])
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Gap (percentage points)")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

fig.suptitle(
    "NHANES Survey-Weighted Fairness Comparison",
    fontsize=15,
    fontweight="bold",
)
save_figure("03_survey_weighted_fairness.png")


# --------------------------------------------------
# Graph 4: Survey-design confidence intervals
# --------------------------------------------------

confidence = pd.read_csv(
    RESULTS / "survey_design_fairness_confidence_intervals.csv"
)

fig, axes = plt.subplots(1, 2, figsize=(13, 6))

for ax, metric in zip(axes, ["TPR", "FPR"]):
    subset = confidence[
        confidence["Metric"] == metric
    ].reset_index(drop=True)

    estimates = subset["Gap"].astype(float).to_numpy() * 100
    lower = subset["CI_Lower"].astype(float).to_numpy() * 100
    upper = subset["CI_Upper"].astype(float).to_numpy() * 100

    errors = np.vstack([
        np.maximum(0, estimates - lower),
        np.maximum(0, upper - estimates),
    ])

    positions = np.arange(len(subset))

    labels = [
        (
            "Sex" if row["Category"] == "Sex"
            else "Race/Ethnicity"
        ) + " - " + (
            "Baseline" if row["Model"] == "Baseline Logistic Regression"
            else "Reweighted"
        )
        for _, row in subset.iterrows()
    ]

    ax.errorbar(
        estimates,
        positions,
        xerr=errors,
        fmt="o",
        color="#0f766e",
        ecolor="#64748b",
        capsize=5,
        markersize=7,
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Fairness gap (percentage points)")
    ax.set_title(f"{metric} Gap", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)

fig.suptitle(
    "Approximate 95% Survey-Design Confidence Intervals",
    fontsize=15,
    fontweight="bold",
)
fig.text(
    0.5,
    0.01,
    "Exploratory intervals; conditional on fitted models and held-out sample.",
    ha="center",
    fontsize=9,
    color="#475569",
)

save_figure("04_survey_design_confidence_intervals.png")


print("\nAll four final research graphs generated successfully!")
