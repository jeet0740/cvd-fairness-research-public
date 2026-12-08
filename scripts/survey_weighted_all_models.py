"""Evaluate saved test predictions with pooled NHANES MEC weights."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LR = "Logistic Regression"
RF = "Random Forest"
REWEIGHTED = "Reweighted Logistic Regression"
SOURCES = {
    "baseline_test_predictions.csv": {
        LR: "LogisticRegression",
        RF: "RandomForest",
    },
    "reweighted_test_predictions.csv": {REWEIGHTED: "Reweighted"},
    "resampled_test_predictions.csv": {"Resampled Logistic Regression": "Resampled"},
    "no_sensitive_test_predictions.csv": {
        "Logistic Regression Without Sensitive Attributes": "LogisticRegression_NoSensitive",
        "Random Forest Without Sensitive Attributes": "RandomForest_NoSensitive",
    },
}
GROUPS = {
    "Sex": ("RIAGENDR", {1: "Male", 2: "Female"}),
    "Race": ("RIDRETH3", {
        1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
        4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other / Multiracial",
    }),
}
METADATA = ["RIAGENDR", "RIDRETH3", "Actual_CVD"]


def read_participants(path):
    data = pd.read_csv(path)
    if data["SEQN"].isna().any() or not data["SEQN"].is_unique:
        raise ValueError(f"Missing or duplicate participant IDs in {path.name}")
    return data.set_index("SEQN")


def load_test_data():
    test = read_participants(RESULTS / "all_models_test_predictions.csv")
    if len(test) != 3396 or test["Actual_CVD"].value_counts().to_dict() != {0: 3012, 1: 384}:
        raise ValueError("Unexpected size or outcome counts in the original test set")

    for filename, models in SOURCES.items():
        original = read_participants(RESULTS / filename)
        if set(original.index) != set(test.index):
            raise ValueError(f"Test participant IDs differ in {filename}")
        columns = METADATA + [
            f"{prefix}_{suffix}"
            for prefix in models.values()
            for suffix in ("Prediction", "Probability")
        ]
        pd.testing.assert_frame_equal(
            test[columns], original.loc[test.index, columns],
            check_dtype=False, rtol=0, atol=1e-15,
            obj=f"Combined predictions versus {filename}",
        )

    prepared = read_participants(ROOT / "data/processed/nhanes_2013_2018_prepared.csv")
    prepared = prepared.rename(columns={"CVD_History": "Actual_CVD"}).loc[test.index]
    pd.testing.assert_frame_equal(
        test[METADATA + ["Survey_Cycle"]], prepared[METADATA + ["Survey_Cycle"]],
        check_dtype=False, check_exact=True, obj="Prepared NHANES metadata",
    )
    # Index alignment joins weights by SEQN. Preserve the original eligibility rule.
    test["WTMEC6YR"] = prepared["WTMEC2YR"] / 3
    test = test.loc[np.isfinite(test["WTMEC6YR"]) & (test["WTMEC6YR"] > 1e-10)].copy()
    if len(test) != 3237:
        raise ValueError(f"Expected 3237 eligible participants, found {len(test)}")
    for category, (code, labels) in GROUPS.items():
        test[category] = test[code].map(labels)
        if test[category].isna().any() or set(test[category]) != set(labels.values()):
            raise ValueError(f"Unexpected demographic groups for {category}")
    return test


def weighted_confusion(data, prediction):
    return confusion_matrix(
        data["Actual_CVD"], data[prediction], labels=[0, 1],
        sample_weight=data["WTMEC6YR"],
    ).ravel()


def rate(numerator, denominator):
    return numerator / denominator if denominator > 0 else np.nan


def evaluate(test):
    performance, subgroups = [], []
    for models in SOURCES.values():
        for model, prefix in models.items():
            prediction = f"{prefix}_Prediction"
            probability = test[f"{prefix}_Probability"]
            if not test[prediction].isin([0, 1]).all() or not probability.between(0, 1).all():
                raise ValueError(f"Invalid predictions or probabilities for {model}")
            tn, fp, fn, tp = weighted_confusion(test, prediction)
            performance.append({
                "Model": model, "Participants": len(test),
                "Weighted_Accuracy": rate(tp + tn, tp + tn + fp + fn),
                "Weighted_Precision": rate(tp, tp + fp),
                "Weighted_Recall": rate(tp, tp + fn),
                "Weighted_F1": rate(2 * tp, 2 * tp + fp + fn),
                "Weighted_ROC_AUC": roc_auc_score(
                    test["Actual_CVD"], probability, sample_weight=test["WTMEC6YR"],
                ),
                "Weighted_FPR": rate(fp, fp + tn),
            })
            for category in GROUPS:
                for group, subset in test.groupby(category):
                    tn, fp, fn, tp = weighted_confusion(subset, prediction)
                    positives = int(subset["Actual_CVD"].sum())
                    subgroups.append({
                        "Model": model, "Category": category, "Group": group,
                        "Participants": len(subset), "CVD_Cases": positives,
                        "Non_CVD_Cases": len(subset) - positives,
                        "Weighted_TPR": rate(tp, tp + fn),
                        "Weighted_FPR": rate(fp, fp + tn),
                    })
    return pd.DataFrame(performance), pd.DataFrame(subgroups)


def compare_gaps(subgroups):
    gaps = []
    for (model, category), groups in subgroups.groupby(["Model", "Category"], sort=False):
        row = {"Model": model, "Category": category}
        for metric in ("TPR", "FPR"):
            rates = groups.set_index("Group")[f"Weighted_{metric}"].dropna()
            row[f"Weighted_{metric}_Gap"] = rates.max() - rates.min() if len(rates) >= 2 else np.nan
            row[f"Highest_{metric}_Group"] = rates.idxmax() if len(rates) >= 2 else None
            row[f"Lowest_{metric}_Group"] = rates.idxmin() if len(rates) >= 2 else None
        gaps.append(row)

    gaps = pd.DataFrame(gaps)
    references = gaps.set_index(["Model", "Category"])
    improvements = []
    for row in gaps.loc[~gaps["Model"].isin([LR, RF])].to_dict("records"):
        model, category = row["Model"], row["Category"]
        baseline = RF if model.startswith(RF) else LR
        comparison = {"Model": model, "Reference_Model": baseline, "Category": category}
        for metric in ("TPR", "FPR"):
            column = f"Weighted_{metric}_Gap"
            baseline_gap = references.loc[(baseline, category), column]
            comparison[f"Baseline_{column}"] = baseline_gap
            comparison[f"Model_{column}"] = row[column]
            comparison[f"{column}_Reduction"] = baseline_gap - row[column]
        improvements.append(comparison)
    return gaps, pd.DataFrame(improvements)


def verify_original(filename, current, keys):
    original = pd.read_csv(RESULTS / filename).set_index(keys)
    current = current.replace({
        "Model": {LR: "Baseline Logistic Regression"},
        "Category": {"Race": "Race/Ethnicity"},
    }).rename(columns={"CVD_Cases": "CVD_Positive"}).set_index(keys)
    pd.testing.assert_frame_equal(
        current.loc[original.index, original.columns], original,
        check_dtype=False, rtol=0, atol=1e-12, obj=filename,
    )


def main():
    test = load_test_data()
    performance, subgroups = evaluate(test)
    gaps, improvements = compare_gaps(subgroups)
    positives = int(test["Actual_CVD"].sum())
    totals = subgroups.groupby(["Model", "Category"])[
        ["Participants", "CVD_Cases", "Non_CVD_Cases"]
    ].sum()
    if not (totals.to_numpy() == [len(test), positives, len(test) - positives]).all():
        raise ValueError("Subgroup counts do not reconcile to the eligible test cohort")
    verify_original("survey_weighted_model_metrics.csv", performance, ["Model"])
    verify_original("survey_weighted_fairness_by_group.csv", subgroups, ["Model", "Category", "Group"])
    verify_original("survey_weighted_fairness_gaps.csv", gaps, ["Model", "Category"])

    outputs = {
        "performance": performance, "subgroups": subgroups,
        "fairness_gaps": gaps, "improvements": improvements,
    }
    print(f"Eligible participants: {len(test)} ({positives} positive, {len(test) - positives} negative)")
    print("Verified original weighted performance, subgroup rates and gaps.")
    for name, table in outputs.items():
        path = RESULTS / f"all_models_weighted_{name}.csv"
        table.to_csv(path, index=False)
        print(f"Wrote {len(table)} rows to {path.name}")


if __name__ == "__main__":
    main()
