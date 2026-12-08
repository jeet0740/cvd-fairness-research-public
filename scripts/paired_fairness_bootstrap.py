"""Paired participant bootstrap for improvements in unweighted gaps."""

import numpy as np
import pandas as pd

from survey_weighted_all_models import (
    GROUPS, LR, RF, REWEIGHTED, RESULTS, SOURCES, read_participants,
)


MODELS = {model: prefix for source in SOURCES.values() for model, prefix in source.items()}
COMPARISONS = {
    model: RF if model.startswith(RF) else LR
    for model in MODELS if model not in (LR, RF)
}
METRICS = {"TPR": 1, "FPR": 0}
SEED = 42
REPLICATES = 5000


def gap(values):
    return np.max(values, axis=-2) - np.min(values, axis=-2)


def interval(values):
    valid = values[np.isfinite(values)]
    return (*np.percentile(valid, [2.5, 97.5]), len(valid)) if len(valid) else (np.nan, np.nan, 0)


def bootstrap(test, models, replicates):
    rng = np.random.default_rng(SEED)
    predictions = test[[f"{MODELS[model]}_Prediction" for model in models]].to_numpy()
    actual = test["Actual_CVD"].to_numpy()
    for category, (code, labels) in GROUPS.items():
        if set(test[code]) != set(labels):
            raise ValueError(f"Unexpected groups for {category}")
        groups = [np.flatnonzero(test[code].to_numpy() == value) for value in sorted(labels)]
        for metric, outcome in METRICS.items():
            def subgroup_rate(indices):
                eligible = indices[actual[indices] == outcome]
                if not len(eligible):
                    return np.full(len(models), np.nan)
                return predictions[eligible].mean(axis=0)

            observed = gap(np.array([subgroup_rate(indices) for indices in groups]))
            if not np.isfinite(observed).all():
                raise ValueError(f"Undefined observed rates for {category} {metric}")
            draws = np.empty((replicates, len(models)))
            for replicate in range(replicates):
                rates = [
                    subgroup_rate(rng.choice(indices, size=len(indices), replace=True))
                    for indices in groups
                ]
                # An undefined rate invalidates the whole gap for this draw.
                draws[replicate] = gap(np.array(rates))
            yield category, metric, observed, draws


def verify_original(test):
    rows = []
    names = ["Baseline Logistic Regression", REWEIGHTED, "Improvement (Baseline - Reweighted)"]
    for category, metric, observed, draws in bootstrap(test, [LR, REWEIGHTED], 2000):
        if category == "Race":
            category = "Race/Ethnicity"
        estimates = [*observed, observed[0] - observed[1]]
        distributions = [draws[:, 0], draws[:, 1], draws[:, 0] - draws[:, 1]]
        for model, estimate, distribution in zip(names, estimates, distributions):
            lower, upper, _ = interval(distribution)
            rows.append((category, metric, model, estimate, lower, upper))
    original = pd.read_csv(RESULTS / "fairness_bootstrap_confidence_intervals.csv")
    pd.testing.assert_frame_equal(
        original, pd.DataFrame(rows, columns=original.columns), rtol=0, atol=1e-12,
    )
    print("Reproduced all 12 original bootstrap rows (2,000 draws, seed 42).")


def comparison_row(model, baseline, category, metric, base_gap, model_gap, lower, upper):
    return {
        "Model": model, "Reference_Model": baseline, "Category": category,
        "Metric": metric, "Baseline_Gap": base_gap, "Mitigation_Gap": model_gap,
        "Improvement": base_gap - model_gap, "CI_Lower": lower, "CI_Upper": upper,
        "Includes_Zero": lower <= 0 <= upper if np.isfinite([lower, upper]).all() else None,
    }


def main():
    test = read_participants(RESULTS / "all_models_test_predictions.csv")
    baseline = read_participants(RESULTS / "baseline_test_predictions.csv")
    reweighted = read_participants(RESULTS / "reweighted_test_predictions.csv")
    pd.testing.assert_index_equal(test.index, baseline.index)
    pd.testing.assert_index_equal(test.index, reweighted.index)
    if len(test) != 3396 or test["Actual_CVD"].value_counts().to_dict() != {0: 3012, 1: 384}:
        raise ValueError("Unexpected test outcomes or participant counts")
    if not test[[f"{prefix}_Prediction" for prefix in MODELS.values()]].isin([0, 1]).all().all():
        raise ValueError("Nonbinary predictions")
    verify_original(test)
    saved_gaps = pd.read_csv(RESULTS / "all_models_fairness_gaps.csv").set_index(["Model", "Category"])
    models = list(MODELS)
    rows = []
    for category, metric, observed, draws in bootstrap(test, models, REPLICATES):
        np.testing.assert_allclose(
            observed, [saved_gaps.loc[(m, category), f"{metric}_Gap"] for m in models],
            rtol=0, atol=1e-12,
        )
        for model, baseline in COMPARISONS.items():
            base_idx, model_idx = models.index(baseline), models.index(model)
            lower, upper, valid = interval(draws[:, base_idx] - draws[:, model_idx])
            row = comparison_row(
                model, baseline, category, metric, observed[base_idx], observed[model_idx], lower, upper,
            )
            rows.append({**row, "Valid_Replicates": valid, "Replicates": REPLICATES, "Seed": SEED})
    pd.DataFrame(rows).to_csv(RESULTS / "all_models_paired_bootstrap_improvements.csv", index=False)


if __name__ == "__main__":
    main()
