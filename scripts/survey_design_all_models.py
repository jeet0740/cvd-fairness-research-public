"""Exploratory NHANES linearization and paired projection intervals."""

import numpy as np
import pandas as pd
from scipy.stats import t

from paired_fairness_bootstrap import COMPARISONS, METRICS, MODELS, comparison_row
from survey_weighted_all_models import GROUPS, LR, RESULTS, ROOT, load_test_data, read_participants


def domain_rates(test, psu_ids, category, outcome):
    weights = test["WTMEC6YR"].to_numpy()
    predictions = test[[f"{prefix}_Prediction" for prefix in MODELS.values()]].to_numpy()
    estimates, contributions = [], []
    labels = sorted(GROUPS[category][1].values())
    for label in labels:
        domain = ((test[category] == label) & (test["Actual_CVD"] == outcome)).to_numpy()
        weight = weights[domain]
        if not len(weight):
            raise ValueError(f"Undefined weighted rate for {category}, {label}, outcome {outcome}")
        pred = predictions[domain]
        rate = np.average(pred, axis=0, weights=weight)
        residual = weight[:, None] * (pred - rate) / weight.sum()
        totals = np.zeros((psu_ids.max() + 1, len(MODELS)))
        np.add.at(totals, psu_ids[domain], residual)
        estimates.append(rate)
        contributions.append(totals[::2] - totals[1::2])
    return labels, np.array(estimates), np.array(contributions)


def projection(base_rates, model_rates, base_psu, model_psu, df):
    """Project simultaneous bounds through max_a min_b (base[a] - model[b])."""
    first, second = np.where(~np.eye(len(base_rates), dtype=bool))
    base_contrasts = base_rates[first] - base_rates[second]
    model_contrasts = model_rates[first] - model_rates[second]
    estimates = base_contrasts[:, None] - model_contrasts[None, :]
    # Difference before squaring preserves covariance between the paired models.
    base_influence = base_psu[first] - base_psu[second]
    model_influence = model_psu[first] - model_psu[second]
    se = np.linalg.norm(base_influence[:, None, :] - model_influence[None, :, :], axis=-1)
    critical = t.ppf(1 - 0.05 / (2 * estimates.size), df)
    lower = (estimates - critical * se).min(axis=1).max()
    upper = (estimates + critical * se).min(axis=1).max()
    return max(-1.0, lower), min(1.0, upper), estimates.size


def main():
    test = load_test_data()
    design_columns = ["Survey_Cycle", "SDMVSTRA", "SDMVPSU"]
    prepared = read_participants(ROOT / "data/processed/nhanes_2013_2018_prepared.csv")
    full = prepared.loc[
        np.isfinite(prepared["WTMEC2YR"]) & (prepared["WTMEC2YR"] > 0), design_columns
    ]
    if full.isna().any().any() or not test.index.isin(full.index).all():
        raise ValueError("Incomplete survey design metadata")
    units = full.drop_duplicates().sort_values(design_columns)
    counts = units.groupby(design_columns[:2]).size()
    if not (counts == 2).all():
        raise ValueError("Expected two masked PSUs per cycle-specific stratum")
    unit_index = pd.MultiIndex.from_frame(units)
    psu_ids = unit_index.get_indexer(pd.MultiIndex.from_frame(full.loc[test.index]))
    if (psu_ids < 0).any() or np.unique(psu_ids).size != len(units):
        raise ValueError("The eligible test domain does not cover the prepared design units")
    design_df = len(units) - len(counts)
    critical = t.ppf(0.975, design_df)

    gaps, improvements = [], []
    models = list(MODELS)
    for category in GROUPS:
        for metric, outcome in METRICS.items():
            labels, rates, contributions = domain_rates(test, psu_ids, category, outcome)
            observed = np.ptp(rates, axis=0)
            for idx, model in enumerate(models):
                high, low = rates[:, idx].argmax(), rates[:, idx].argmin()
                se = np.linalg.norm(contributions[high, :, idx] - contributions[low, :, idx])
                gaps.append({
                    "Category": category, "Model": model, "Metric": metric,
                    "Highest_Group": labels[high], "Lowest_Group": labels[low],
                    "Gap": observed[idx], "Approx_SE": se,
                    "CI_Lower": max(0.0, observed[idx] - critical * se),
                    "CI_Upper": min(1.0, observed[idx] + critical * se),
                    "Design_DF": design_df,
                })
            for model, baseline in COMPARISONS.items():
                base_idx, model_idx = models.index(baseline), models.index(model)
                lower, upper, contrasts = projection(
                    rates[:, base_idx], rates[:, model_idx],
                    contributions[:, :, base_idx], contributions[:, :, model_idx], design_df,
                )
                row = comparison_row(
                    model, baseline, category, metric,
                    observed[base_idx], observed[model_idx], lower, upper,
                )
                improvements.append({**row, "Design_DF": design_df, "Simultaneous_Contrasts": contrasts})

    gaps = pd.DataFrame(gaps)
    saved = pd.read_csv(RESULTS / "all_models_weighted_fairness_gaps.csv").set_index(["Model", "Category"])
    for row in gaps.itertuples():
        np.testing.assert_allclose(
            row.Gap, saved.loc[(row.Model, row.Category), f"Weighted_{row.Metric}_Gap"],
            rtol=0, atol=1e-12,
        )
    keys = ["Category", "Model", "Metric"]
    original = pd.read_csv(RESULTS / "survey_design_fairness_confidence_intervals.csv").set_index(keys)
    aligned = gaps.replace({
        "Model": {LR: "Baseline Logistic Regression"}, "Category": {"Race": "Race/Ethnicity"},
    }).set_index(keys)
    pd.testing.assert_frame_equal(
        original, aligned.loc[original.index, original.columns], rtol=0, atol=1e-12,
    )
    print(f"Reproduced 8 original survey intervals. {len(test)} eligible participants, "
          f"{len(counts)} strata, {len(units)} PSUs, {design_df} design degrees of freedom.")
    gaps.to_csv(RESULTS / "all_models_survey_design_gap_intervals.csv", index=False)
    pd.DataFrame(improvements).to_csv(
        RESULTS / "all_models_survey_design_paired_improvements.csv", index=False,
    )


if __name__ == "__main__":
    main()
