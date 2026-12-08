
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data" / "processed" / "nhanes_2013_2018_prepared.csv"

RESULTS.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

baseline = pd.read_csv(
    RESULTS / "baseline_test_predictions.csv"
)

reweighted = pd.read_csv(
    RESULTS / "reweighted_test_predictions.csv"
)

nhanes = pd.read_csv(DATA)


# ============================================================
# 3. VERIFY PARTICIPANT IDS
# ============================================================

for name, df in [
    ("baseline", baseline),
    ("reweighted", reweighted),
    ("NHANES", nhanes),
]:
    if "SEQN" not in df.columns:
        raise ValueError(f"SEQN missing from {name}")

    if df["SEQN"].isna().any():
        raise ValueError(f"Missing SEQN values in {name}")

    if df["SEQN"].duplicated().any():
        raise ValueError(f"Duplicate SEQN values in {name}")


# ============================================================
# 4. MERGE BASELINE AND REWEIGHTED PREDICTIONS
# ============================================================

rw = reweighted[
    ["SEQN", "Actual_CVD", "Reweighted_Prediction"]
].rename(
    columns={"Actual_CVD": "RW_Actual_CVD"}
)

test = baseline.merge(
    rw,
    on="SEQN",
    how="inner",
    validate="one_to_one",
)

if len(test) != len(baseline) or len(test) != len(reweighted):
    raise ValueError(
        "Baseline and reweighted prediction files "
        "do not contain identical participants."
    )

if not (
    test["Actual_CVD"] == test["RW_Actual_CVD"]
).all():
    raise ValueError("Actual CVD labels do not match.")


# ============================================================
# 5. ADD NHANES SURVEY DESIGN INFORMATION
# ============================================================

survey_columns = [
    "SEQN",
    "WTMEC2YR",
    "Survey_Cycle",
    "SDMVSTRA",
    "SDMVPSU",
]

test = test.merge(
    nhanes[survey_columns],
    on="SEQN",
    how="left",
    validate="one_to_one",
    suffixes=("", "_NHANES"),
)

required_columns = [
    "WTMEC2YR",
    "Survey_Cycle",
    "SDMVSTRA",
    "SDMVPSU",
]

if test[required_columns].isna().any().any():
    raise ValueError(
        "Missing survey weights or design variables."
    )

# Combine three NHANES 2-year cycles
test["WTMEC6YR"] = test["WTMEC2YR"] / 3.0

# Exclude zero examination weights
test = test[
    np.isfinite(test["WTMEC6YR"])
    & (test["WTMEC6YR"] > 0)
].copy()


# ============================================================
# 6. CREATE UNIQUE SURVEY STRATA
# ============================================================

test["Design_Stratum"] = (
    test["Survey_Cycle"].astype(str)
    + "_"
    + test["SDMVSTRA"].astype(int).astype(str)
)

STRATA = sorted(test["Design_Stratum"].unique())

# Two PSUs should be represented within every stratum
psu_counts = test.groupby("Design_Stratum")[
    "SDMVPSU"
].nunique()

if not (psu_counts == 2).all():
    raise ValueError(
        "Some survey strata do not contain exactly two PSUs."
    )

PSU_CODES = sorted(test["SDMVPSU"].unique())

if len(PSU_CODES) != 2:
    raise ValueError(
        "Expected exactly two PSU codes."
    )

# Number of PSUs minus number of strata
DESIGN_DF = int(psu_counts.sum() - len(STRATA))


# ============================================================
# 7. DEMOGRAPHIC LABELS
# ============================================================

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

test["Sex"] = test["RIAGENDR"].map(SEX_LABELS)

test["Race/Ethnicity"] = test["RIDRETH3"].map(
    RACE_LABELS
)

MODELS = {
    "Baseline Logistic Regression":
        "LogisticRegression_Prediction",

    "Reweighted Logistic Regression":
        "Reweighted_Prediction",
}


# ============================================================
# 8. WEIGHTED RATE AND PSU CONTRIBUTIONS
# ============================================================

def rate_and_psu_contributions(
    data,
    prediction_col,
    category,
    group,
    actual,
):
    """
    Calculate a survey-weighted TPR or FPR and its
    linearized PSU contributions.

    TPR: actual == 1
    FPR: actual == 0

    Observations outside the demographic/outcome domain
    contribute zero to the linearized estimating equation.
    """

    domain = (
        (data[category] == group)
        & (data["Actual_CVD"] == actual)
    )

    weights = data["WTMEC6YR"].to_numpy()
    predictions = data[prediction_col].to_numpy()
    domain_arr = domain.to_numpy()

    denominator = np.sum(
        weights * domain_arr
    )

    if denominator <= 0:
        return np.nan, None

    rate = np.sum(
        weights
        * domain_arr
        * (predictions == 1)
    ) / denominator

    # Linearized contribution for a weighted ratio
    residual = (
        weights
        * domain_arr
        * ((predictions == 1) - rate)
        / denominator
    )

    temp = data[
        ["Design_Stratum", "SDMVPSU"]
    ].copy()

    temp["Residual"] = residual

    psu_totals = (
        temp.groupby(
            ["Design_Stratum", "SDMVPSU"]
        )["Residual"]
        .sum()
        .unstack(fill_value=0)
        .reindex(
            index=STRATA,
            columns=PSU_CODES,
            fill_value=0,
        )
    )

    # PSU differences for each survey stratum
    psu_differences = (
        psu_totals[PSU_CODES[0]]
        - psu_totals[PSU_CODES[1]]
    ).to_numpy()

    return rate, psu_differences


# ============================================================
# 9. CALCULATE FAIRNESS GAPS AND CONFIDENCE INTERVALS
# ============================================================

rows = []

critical = t.ppf(
    0.975,
    df=DESIGN_DF,
)

for category in ["Sex", "Race/Ethnicity"]:

    groups = sorted(
        test[category].dropna().unique()
    )

    for model_name, prediction_col in MODELS.items():

        for metric, actual in [
            ("TPR", 1),
            ("FPR", 0),
        ]:

            group_results = []

            for group in groups:

                rate, contributions = (
                    rate_and_psu_contributions(
                        test,
                        prediction_col,
                        category,
                        group,
                        actual,
                    )
                )

                if np.isfinite(rate):
                    group_results.append(
                        {
                            "Group": group,
                            "Rate": rate,
                            "Contributions": contributions,
                        }
                    )

            if len(group_results) < 2:
                raise ValueError(
                    f"Insufficient groups for {category}, "
                    f"{model_name}, {metric}"
                )

            highest = max(
                group_results,
                key=lambda x: x["Rate"],
            )

            lowest = min(
                group_results,
                key=lambda x: x["Rate"],
            )

            # Observed fairness gap
            gap = (
                highest["Rate"]
                - lowest["Rate"]
            )

            # Difference in linearized PSU contributions.
            # Includes covariance between group rates.
            gap_psu_differences = (
                highest["Contributions"]
                - lowest["Contributions"]
            )

            # Two PSUs per stratum:
            # variance contribution = (PSU1 - PSU2)^2
            gap_variance = np.sum(
                gap_psu_differences ** 2
            )

            gap_se = np.sqrt(
                max(gap_variance, 0.0)
            )

            margin = critical * gap_se

            ci_lower = max(
                0.0,
                gap - margin,
            )

            ci_upper = min(
                1.0,
                gap + margin,
            )

            rows.append(
                {
                    "Category": category,
                    "Model": model_name,
                    "Metric": metric,
                    "Highest_Group": highest["Group"],
                    "Lowest_Group": lowest["Group"],
                    "Gap": gap,
                    "Approx_SE": gap_se,
                    "CI_Lower": ci_lower,
                    "CI_Upper": ci_upper,
                }
            )


# ============================================================
# 10. SAVE RESULTS
# ============================================================

output = pd.DataFrame(rows)

output_path = (
    RESULTS
    / "survey_design_fairness_confidence_intervals.csv"
)

output.to_csv(
    output_path,
    index=False,
)


# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

print(
    "SURVEY-DESIGN FAIRNESS CONFIDENCE INTERVALS"
)
print("-------------------------------------------")

print(
    "Eligible test participants:",
    len(test),
)

print(
    "Cycle-specific strata:",
    len(STRATA),
)

print(
    "Design degrees of freedom:",
    DESIGN_DF,
)

print("\nRESULTS")

print(
    output.round(4).to_string(index=False)
)

print("\nSaved:")
print(output_path)

print(
    "\nNOTE: These are exploratory linearization-based "
    "confidence intervals conditional on the fitted "
    "models and held-out test sample. They account "
    "for covariance between the two selected group "
    "rates, but not uncertainty in selecting the "
    "maximum/minimum groups, model training, or "
    "the random train/test split."
)
