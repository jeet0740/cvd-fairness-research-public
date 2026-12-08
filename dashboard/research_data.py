"""Read the project's saved evaluation data. No model fitting occurs here."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
LR, RF = "Logistic Regression", "Random Forest"
MODELS = {
    LR: ("Baseline LR", "LogisticRegression", "#225A91"),
    RF: ("Baseline RF", "RandomForest", "#9A4616"),
    "Reweighted Logistic Regression": ("Reweighted LR", "Reweighted", "#00766D"),
    "Resampled Logistic Regression": ("Resampled LR", "Resampled", "#6C4A91"),
    "Logistic Regression Without Sensitive Attributes": ("LR without sex/race", "LogisticRegression_NoSensitive", "#9C365F"),
    "Random Forest Without Sensitive Attributes": ("RF without sex/race", "RandomForest_NoSensitive", "#635619"),
}
NAMES = {model: spec[0] for model, spec in MODELS.items()}
COLORS = {spec[0]: spec[2] for spec in MODELS.values()}
SEX = {1: "Male", 2: "Female"}
RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White",
        4: "Non-Hispanic Black", 6: "Non-Hispanic Asian", 7: "Other / Multiracial"}
PREDICTORS = {
    "RIDAGEYR": "Age (years)", "BMXBMI": "BMI (kg/m²)", "Systolic_BP": "Systolic BP (mm Hg)",
    "Diastolic_BP": "Diastolic BP (mm Hg)", "LBXTC": "Total cholesterol (mg/dL)",
    "LBDHDD": "HDL cholesterol (mg/dL)", "Diabetes": "Diabetes", "Smoking_Status": "Smoking status",
}
METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "FPR"]
CI_FILES = {
    "Ordinary paired bootstrap": "all_models_paired_bootstrap_improvements",
    "Paired survey design": "all_models_survey_design_paired_improvements",
    "Individual weighted gaps": "all_models_survey_design_gap_intervals",
}


@st.cache_data(show_spinner=False)
def _read(path, modified):
    return pd.read_csv(path)


def read(path):
    path = ROOT / path
    return _read(path, path.stat().st_mtime_ns)


def result(stem):
    return read(f"results/{stem}.csv")


def aggregate(stem):
    return read(f"dashboard/aggregates/{stem}.csv")


def normalize(frame):
    return frame.rename(columns=lambda name: name.removeprefix("Weighted_"))


def performance(weighted):
    if weighted:
        return normalize(result("all_models_weighted_performance"))
    data = pd.concat([result(f"{name}_model_metrics")
                      for name in ("baseline", "reweighted", "resampled", "no_sensitive")])
    counts = subgroups(False).query("Category == 'Sex'").groupby("Model")[["FP", "TN"]].sum()
    return data.assign(FPR=data.Model.map(counts.FP / (counts.FP + counts.TN)))


def gaps(weighted):
    return normalize(result("all_models_weighted_fairness_gaps" if weighted else "all_models_fairness_gaps"))


def subgroups(weighted):
    return normalize(result("all_models_weighted_subgroups" if weighted else "all_models_subgroup_fairness"))


def improvements(weighted):
    stem = "all_models_weighted_improvements" if weighted else "all_models_fairness_improvements"
    data = result(stem)
    data.columns = data.columns.str.replace("Weighted_", "", regex=False)
    for metric in ("TPR", "FPR"):
        base = data[f"Baseline_{metric}_Gap"]
        data[f"{metric} reduction (pp)"] = 100 * data[f"{metric}_Gap_Reduction"]
        data[f"{metric} reduction (%)"] = data[f"{metric} reduction (pp)"] / base.where(base.ne(0))
    return data


def diagnostics(model, weighted):
    counts = aggregate("confusion_matrices")
    row = counts.loc[counts.Model.eq(model) & counts.Weighted.eq(weighted), ["TN", "FP", "FN", "TP"]]
    if len(row) != 1:
        raise ValueError(f"Expected one confusion matrix for {model}.")
    curves = aggregate("roc_curves")
    curve = curves.loc[curves.Model.eq(model) & curves.Weighted.eq(weighted), ["FPR", "TPR"]]
    return row.to_numpy().reshape(2, 2), None if curve.empty else (curve.FPR, curve.TPR)


def cohort():
    return aggregate("cohort").set_index("Measure").Count.to_dict()
