"""Refresh cloud dashboard tables from existing local data and saved predictions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dashboard"))
from research_data import MODELS, PREDICTORS, RACE, SEX, performance

OUTPUT = ROOT / "dashboard" / "aggregates"


def eligible(data):
    return np.isfinite(data.Weight) & data.Weight.gt(1e-10)


def main():
    data = pd.read_csv(ROOT / "data/processed/nhanes_2013_2018_prepared.csv")
    data["Weight"] = data.WTMEC2YR / 3
    test = pd.read_csv(ROOT / "results/all_models_test_predictions.csv").merge(
        data[["SEQN", "Weight", "CVD_History"]], on="SEQN", validate="one_to_one")
    assert len(test) == 3396 and test.Actual_CVD.eq(test.CVD_History).all()
    test_weighted = test.loc[eligible(test)]
    known = int(data.CVD_History.notna().sum())
    cohort = {"Adults": len(data), "Labeled": known, "Training": known - len(test),
              "Test": len(test), "MEC eligible": len(test_weighted),
              "Excluded": len(test) - len(test_weighted), "Test cases": int(test.Actual_CVD.sum()),
              "MEC test cases": int(test_weighted.Actual_CVD.sum())}

    categories = {
        "Sex": data.RIAGENDR.map(SEX), "Race/ethnicity": data.RIDRETH3.map(RACE),
        "Diabetes": data.Diabetes.map({0: "No", 1: "Yes"}),
        "Smoking_Status": data.Smoking_Status.map({0: "Never", 1: "Former", 2: "Current"}),
    }
    values = data.assign(**categories)
    fields = [*PREDICTORS, "Sex", "Race/ethnicity"]
    bins = {field: np.histogram_bin_edges(data[field].dropna(), bins=15 if field == "RIDAGEYR" else 20)
            for field in PREDICTORS if field not in categories}
    strata = [("All adults", values)]
    for field in ("Sex", "Race/ethnicity"):
        strata.extend((f"{field} · {label}", group) for label, group in values.groupby(field))
    for lower, upper in ((20, 39), (40, 59), (60, 80)):
        strata.append((f"Age · {lower}–{upper}", values.loc[values.RIDAGEYR.between(lower, upper)]))
    summary, distributions, missing = [], [], []
    for label, group in strata:
        labeled = group.loc[group.CVD_History.notna()]
        mec = labeled.loc[eligible(labeled)]
        positive = int(labeled.CVD_History.sum())
        summary.append((label, len(group), len(labeled), positive, len(labeled) - positive,
                        len(group) - len(labeled), len(mec),
                        100 * np.average(mec.CVD_History, weights=mec.Weight)))
        for field in fields:
            series = group[field].dropna()
            missing.append((label, field, len(group) - len(series)))
            if field in bins:
                counts, edges = np.histogram(series, bins=bins[field])
                table = zip((f"{a:.1f} to {b:.1f}" for a, b in zip(edges[:-1], edges[1:])), counts)
            else:
                table = series.value_counts().items()
            distributions.extend((label, field, name, count) for name, count in table)

    matrices, curves = [], []
    for weighted, sample in ((False, test), (True, test_weighted)):
        weights = sample.Weight if weighted else None
        saved = performance(weighted).set_index("Model")
        for model, (_, prefix, _) in MODELS.items():
            actual = sample.Actual_CVD
            tn, fp, fn, tp = confusion_matrix(actual, sample[f"{prefix}_Prediction"],
                                              labels=[0, 1], sample_weight=weights).ravel()
            fpr, tpr, _ = roc_curve(actual, sample[f"{prefix}_Probability"], sample_weight=weights)
            auc = np.trapezoid(tpr, fpr)
            np.testing.assert_allclose(
                [(tn + tp) / (tn + fp + fn + tp), tp / (tp + fn), fp / (fp + tn), auc],
                saved.loc[model, ["Accuracy", "Recall", "FPR", "ROC_AUC"]].to_numpy(dtype=float),
                atol=1e-12, rtol=0,
            )
            matrices.append((model, weighted, tn, fp, fn, tp))
            # Publish operating-rate coordinates only, without threshold values or individual scores.
            curves.extend((model, weighted, x, y) for x, y in zip(fpr, tpr))

    tables = {
        "cohort": pd.DataFrame(cohort.items(), columns=["Measure", "Count"]),
        "explorer_summary": pd.DataFrame(summary, columns=[
            "Cohort", "Participants", "Labeled", "CVD cases", "Non-CVD cases", "Unknown",
            "MEC denominator", "Weighted prevalence (%)"]),
        "explorer_distributions": pd.DataFrame(distributions, columns=["Cohort", "Field", "Bin", "Participants"]),
        "explorer_missing": pd.DataFrame(missing, columns=["Cohort", "Field", "Missing"]),
        "confusion_matrices": pd.DataFrame(matrices, columns=["Model", "Weighted", "TN", "FP", "FN", "TP"]),
        "roc_curves": pd.DataFrame(curves, columns=["Model", "Weighted", "FPR", "TPR"]),
    }
    OUTPUT.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(OUTPUT / f"{name}.csv", index=False)
        print(f"{name}: {len(table)} rows")


if __name__ == "__main__":
    main()
