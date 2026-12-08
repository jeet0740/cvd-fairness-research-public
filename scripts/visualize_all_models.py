"""Render the final NHANES figures from saved data and evaluation tables."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "figures/final_all_models"
PREPARED = "data/processed/nhanes_2013_2018_prepared.csv"
PREDICTIONS = "all_models_test_predictions.csv"
PERFORMANCE = [
    "baseline_model_metrics.csv", "reweighted_model_metrics.csv",
    "resampled_model_metrics.csv", "no_sensitive_model_metrics.csv",
]
WEIGHTED_PERFORMANCE = "all_models_weighted_performance.csv"
GAPS = ["all_models_fairness_gaps.csv", "all_models_weighted_fairness_gaps.csv"]
SUBGROUPS = ["all_models_subgroup_fairness.csv", "all_models_weighted_subgroups.csv"]
REDUCTIONS = "all_models_weighted_improvements.csv"
BOOTSTRAP = "all_models_paired_bootstrap_improvements.csv"
PAIRED_SURVEY = "all_models_survey_design_paired_improvements.csv"
INDIVIDUAL_SURVEY = "all_models_survey_design_gap_intervals.csv"

STYLES = {
    "Logistic Regression": ("Baseline LR", "#225A91", "o"),
    "Random Forest": ("Baseline RF", "#9A4616", "s"),
    "Reweighted Logistic Regression": ("Reweighted LR", "#00766D", "^"),
    "Resampled Logistic Regression": ("Resampled LR", "#6C4A91", "D"),
    "Logistic Regression Without Sensitive Attributes": ("LR without sex/race", "#9C365F", "v"),
    "Random Forest Without Sensitive Attributes": ("RF without sex/race", "#635619", "P"),
}
MODELS = list(STYLES)
MITIGATIONS = MODELS[2:]
CATEGORIES = {"Sex": "Sex", "Race": "Race/ethnicity"}
PANELS = [(category, metric) for category in CATEGORIES for metric in ("TPR", "FPR")]
METRIC_LABELS = {
    "Accuracy": "Accuracy", "Precision": "Precision", "Recall": "Recall",
    "F1": "F1 score", "ROC_AUC": "ROC-AUC", "FPR": "FPR",
}


def read(filename):
    path = ROOT / (filename if "/" in filename else f"results/{filename}")
    return pd.read_csv(path)


def complete(table, keys, expected, columns):
    indexed = table.set_index(keys)
    if not indexed.index.is_unique or set(indexed.index) != set(expected):
        raise ValueError(f"Unexpected or duplicate entries for {keys}")
    if not np.isfinite(indexed[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"Missing or nonfinite values in {columns}")
    return indexed


def title(fig, heading, note=None):
    fig.suptitle(heading, fontweight="bold")
    if note:
        fig.supxlabel(note, fontsize=10, color="#425466")


def grid(ax, axis="x"):
    ax.grid(axis=axis, color="#DFE5EA", linewidth=0.7)
    ax.set_axisbelow(True)


def key(fig, note):
    handles = [
        Line2D([], [], color=color, marker=marker, linestyle="none", label=label)
        for label, color, marker in STYLES.values()
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=3, frameon=False,
               title=note, title_fontsize=10)


def flow(prepared, predictions, weighted):
    if not prepared.SEQN.is_unique or not predictions.SEQN.is_unique:
        raise ValueError("Duplicate participants in cohort data")
    outcomes = prepared.set_index("SEQN")["CVD_History"]
    np.testing.assert_array_equal(outcomes.loc[predictions.SEQN], predictions.Actual_CVD)
    total, labeled, test = len(prepared), outcomes.count(), len(predictions)
    weights = prepared.set_index("SEQN").loc[predictions.SEQN, "WTMEC2YR"] / 3
    eligible = int((np.isfinite(weights) & (weights > 1e-10)).sum())
    if not weighted["Participants"].eq(eligible).all():
        raise ValueError("Weighted eligibility count differs from saved performance")
    nodes = {
        "adult": (0.40, 0.88, "Adults aged 20 or older", total),
        "unknown": (0.80, 0.69, "Unknown CVD history", total - labeled),
        "labeled": (0.40, 0.58, "Known CVD history status", labeled),
        "train": (0.19, 0.34, "Training participants", labeled - test),
        "test": (0.60, 0.34, "Held-out test participants", test),
        "eligible": (0.60, 0.10, "Eligible for survey weighting", eligible),
    }
    fig, ax = plt.subplots(figsize=(10, 5.5), layout="constrained")
    title(fig, "NHANES 2013–2018 cohort and analysis samples")
    ax.set_axis_off()
    for source, destination in [
        ("adult", "unknown"), ("adult", "labeled"), ("labeled", "train"),
        ("labeled", "test"), ("test", "eligible"),
    ]:
        x1, y1, *_ = nodes[source]
        x2, y2, *_ = nodes[destination]
        ax.annotate("", (x2, y2 + .065), (x1, y1 - .065), xycoords="axes fraction",
                    arrowprops={"arrowstyle": "->", "color": "#506575", "lw": 1.5})
    for x, y, label, count in nodes.values():
        ax.text(x, y, f"{label}\n{count:,}", transform=ax.transAxes, ha="center", va="center",
                bbox={"boxstyle": "round,pad=.65", "fc": "#F3F7FA", "ec": "#7991A3"})
    return fig


def metric_panels(panels, heading, unit, limits):
    rows = (len(panels) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(11, 2.55 * rows + .65), layout="constrained")
    title(fig, heading)
    for ax, (label, values) in zip(axes.flat, panels.items()):
        values = values.loc[MODELS] * 100
        ax.barh(range(len(MODELS)), values, color=[STYLES[m][1] for m in MODELS], height=.63)
        ax.set_yticks(range(len(MODELS)), [STYLES[m][0] for m in MODELS])
        ax.invert_yaxis()
        ax.set(xlim=limits, title=label, xlabel=unit)
        grid(ax)
    return fig


def gap_panels(table):
    return {
        f"{CATEGORIES[category]} · {metric}": table.xs(category, level="Category")[f"{metric}_Gap"]
        for category, metric in PANELS
    }


def accuracy_recall(performance):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), sharey=True, layout="constrained")
    title(fig, "High accuracy can coexist with low CVD history recall")
    for ax, table, heading in zip(axes, performance, ("Unweighted", "Survey-weighted")):
        for y, (model, row) in enumerate(table.loc[MODELS].iterrows()):
            color = STYLES[model][1]
            a, r = row[["Accuracy", "Recall"]] * 100
            ax.hlines(y, min(a, r), max(a, r), color=color, alpha=.7, lw=2)
            ax.scatter(a, y, color=color, marker="s", zorder=3)
            ax.scatter(r, y, facecolors="white", edgecolors=color, marker="o", zorder=3)
        ax.set(xlim=(0, 100), xlabel="Score (%)", title=heading)
        grid(ax)
    axes[0].set_yticks(range(len(MODELS)), [STYLES[m][0] for m in MODELS])
    axes[0].invert_yaxis()
    fig.legend(handles=[
        Line2D([], [], color="#293846", marker="s", linestyle="none", label="Accuracy"),
        Line2D([], [], color="#293846", marker="o", markerfacecolor="white",
               linestyle="none", label="Recall"),
    ], loc="outside lower center", ncols=2, frameon=False)
    return fig


def subgroups(table, metrics, weighted):
    fig, axes = plt.subplots(1, len(metrics), figsize=(7.0 * len(metrics), 7.0),
                             squeeze=False, layout="constrained")
    heading = "Survey-weighted" if weighted else "Unweighted"
    title(fig, f"{heading} subgroup {' and '.join(metrics)}")
    panel_groups = table.loc[MODELS[0]].sort_index(ascending=[False, True])
    y = np.arange(len(panel_groups), dtype=float)
    y[panel_groups.index.get_level_values("Category") == "Race"] += .5
    for ax, metric in zip(axes[0], metrics):
        counts = panel_groups["CVD_Cases" if metric == "TPR" else "Non_CVD_Cases"]
        labels = [f"{group}  (n={n:,})" for (_, group), n in counts.items()]
        for index, model in enumerate(MODELS):
            _, color, marker = STYLES[model]
            rates = table.loc[model].loc[panel_groups.index, metric]
            ax.scatter(rates * 100, y + (index - 2.5) * .105, c=color, marker=marker,
                       s=32, zorder=3)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.axhline(1.75, color="#C3CED6", lw=.8)
        ax.set(xlim=(-2, 102), xlabel=f"{metric} (%)", title=metric)
        ax.set_xticks(np.arange(0, 101, 20))
        grid(ax)
    key(fig, "n = observed cases in the rate denominator")
    return fig


def relative_reductions(table):
    fig, axes = plt.subplots(4, 2, figsize=(11, 9.5), layout="constrained")
    title(fig, "Survey-weighted fairness gap reductions",
          "LR variants reference baseline LR; RF without sex/race references baseline RF.")
    for (category, metric), row in zip(PANELS, axes):
        data = table.xs(category, level="Category").loc[MITIGATIONS]
        delta = data[f"Weighted_{metric}_Gap_Reduction"]
        base = data[f"Baseline_Weighted_{metric}_Gap"]
        np.testing.assert_allclose(delta, base - data[f"Model_Weighted_{metric}_Gap"], atol=1e-12)
        for ax, values, label, limits in zip(
            row, [100 * delta / base, 100 * delta],
            ["Relative reduction (%)", "Absolute reduction (percentage points)"],
            [(0, 100), (0, 30)],
        ):
            ax.barh(range(4), values, color=[STYLES[m][1] for m in MITIGATIONS], height=.62)
            ax.set_yticks(range(4), [STYLES[m][0] for m in MITIGATIONS])
            ax.invert_yaxis()
            ax.set(title=f"{CATEGORIES[category]} · {metric}", xlabel=label, xlim=limits)
            grid(ax)
    return fig


def forest(table, heading, note, paired, limits=None):
    models = MITIGATIONS if paired else MODELS
    estimate = "Improvement" if paired else "Gap"
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.9), layout="constrained")
    title(fig, heading, note)
    for ax, (category, metric) in zip(axes.flat, PANELS):
        rows = table.xs((category, metric), level=("Category", "Metric")).loc[models]
        if paired:
            ax.axvline(0, color="#34495A", linewidth=1, linestyle="--")
        for y, (model, row) in enumerate(rows.iterrows()):
            _, color, marker = STYLES[model]
            lo, hi, point = 100 * row[["CI_Lower", "CI_Upper", estimate]]
            ax.hlines(y, lo, hi, color=color, lw=2)
            ax.vlines([lo, hi], y - .09, y + .09, color=color, lw=1)
            ax.scatter(point, y, color=color, marker=marker, zorder=3)
        labels = [STYLES[m][0] for m in models]
        if paired:
            labels = [f"{label} vs {STYLES[ref][0]}" for label, ref in zip(labels, rows.Reference_Model)]
        ax.set_yticks(range(len(models)), labels)
        ax.set_ylim(len(models) - .55, -.45)
        ax.set(title=f"{CATEGORIES[category]} · {metric}",
               xlabel=f"{'Gap reduction' if paired else 'Gap'} (percentage points)")
        if limits:
            ax.set_xlim(*limits)
        grid(ax)
    return fig


def tradeoffs(performance, gaps):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), layout="constrained")
    title(fig, "Recall and TPR gaps across models")
    for row, scores, table, heading in zip(axes, performance, gaps, ("Unweighted", "Survey-weighted")):
        for ax, (category, label) in zip(row, CATEGORIES.items()):
            x = table.xs(category, level="Category").loc[MODELS, "TPR_Gap"] * 100
            y = scores.loc[MODELS, "Recall"] * 100
            for model in MODELS:
                _, color, marker = STYLES[model]
                ax.scatter(x[model], y[model], c=color, marker=marker, s=70, zorder=3)
            ax.set(title=f"{heading} · {label}", xlim=(-2, 60), ylim=(20, 90),
                   xlabel="TPR gap (percentage points)", ylabel="Recall (%)")
            grid(ax, "both")
    key(fig, "Each TPR gap captures one aspect of model behavior.")
    return fig


def save(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bounds = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
    if not (fig.bbox.padded(1).contains(bounds.x0, bounds.y0)
            and fig.bbox.padded(1).contains(bounds.x1, bounds.y1)):
        raise RuntimeError(f"Layout exceeds canvas for {stem}")
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{stem}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "text.color": "#182633", "axes.labelcolor": "#182633", "pdf.fonttype": 42,
    })
    weighted = read(WEIGHTED_PERFORMANCE).rename(columns=lambda c: c.removeprefix("Weighted_"))
    unweighted = pd.concat([read(path) for path in PERFORMANCE], ignore_index=True)
    counts = read(SUBGROUPS[0]).query("Category == 'Sex'").groupby("Model")[["FP", "TN"]].sum()
    unweighted["FPR"] = unweighted["Model"].map(counts["FP"] / counts.sum(axis=1))
    performance = [complete(d, "Model", MODELS, list(METRIC_LABELS))
                   for d in (unweighted, weighted)]
    model_categories = [(m, c) for m in MODELS for c in CATEGORIES]
    gaps = [
        complete(read(path).rename(columns=lambda c: c.removeprefix("Weighted_")),
                 ["Model", "Category"], model_categories, ["TPR_Gap", "FPR_Gap"])
        for path in GAPS
    ]
    group_tables = []
    for path, gap_table in zip(SUBGROUPS, gaps):
        data = read(path).rename(columns=lambda c: c.removeprefix("Weighted_"))
        groups = data.loc[data.Model == MODELS[0], ["Category", "Group"]]
        if groups.groupby("Category").size().to_dict() != {"Sex": 2, "Race": 6}:
            raise ValueError("Unexpected subgroup roster")
        counts = ["Participants", "CVD_Cases", "Non_CVD_Cases"]
        table = complete(data, ["Model", "Category", "Group"],
                         [(m, c, g) for m in MODELS for c, g in groups.itertuples(index=False)],
                         ["TPR", "FPR", *counts])
        for model in MODELS:
            pd.testing.assert_frame_equal(table.loc[model, counts], table.loc[MODELS[0], counts])
        rates = table.groupby(level=["Model", "Category"])[["TPR", "FPR"]]
        np.testing.assert_allclose(rates.max() - rates.min(),
                                   gap_table.loc[rates.max().index, ["TPR_Gap", "FPR_Gap"]],
                                   atol=1e-12)
        group_tables.append(table)
    intervals = []
    for path, models, estimate, gap_table in [
        (BOOTSTRAP, MITIGATIONS, "Improvement", gaps[0]),
        (PAIRED_SURVEY, MITIGATIONS, "Improvement", gaps[1]),
        (INDIVIDUAL_SURVEY, MODELS, "Gap", gaps[1]),
    ]:
        table = complete(read(path), ["Model", "Category", "Metric"],
                         [(m, c, t) for m in models for c, t in PANELS],
                         [estimate, "CI_Lower", "CI_Upper"])
        if (table.CI_Lower > table.CI_Upper).any():
            raise ValueError(f"Reversed interval bounds in {path}")
        for (model, category, metric), row in table.iterrows():
            expected = gap_table.loc[(model, category), f"{metric}_Gap"]
            if estimate == "Improvement":
                baseline = gap_table.loc[(row.Reference_Model, category), f"{metric}_Gap"]
                np.testing.assert_allclose([row.Baseline_Gap, row.Mitigation_Gap], [baseline, expected])
                expected = baseline - expected
            np.testing.assert_allclose(row[estimate], expected, atol=1e-12)
        intervals.append(table)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    save(flow(read(PREPARED), read(PREDICTIONS), weighted), "01_cohort_flow")
    for idx, heading in enumerate(("Unweighted", "Survey-weighted")):
        table = performance[idx]
        panels = {label: table[name] for name, label in METRIC_LABELS.items() if name in table}
        save(metric_panels(panels, f"{heading} predictive performance", "Score (%)", (0, 100)),
             ("02_unweighted_performance", "03_weighted_performance")[idx])
        save(metric_panels(gap_panels(gaps[idx]), f"{heading} fairness gaps",
                           "Gap (percentage points)", (0, 60)),
             ("05_unweighted_fairness_gaps", "06_weighted_fairness_gaps")[idx])
    save(accuracy_recall(performance), "04_accuracy_vs_recall")
    save(subgroups(group_tables[0], ["TPR"], False), "07_unweighted_subgroup_tpr")
    save(subgroups(group_tables[0], ["FPR"], False), "08_unweighted_subgroup_fpr")
    save(subgroups(group_tables[1], ["TPR", "FPR"], True), "09_weighted_subgroup_rates")
    reductions = complete(
        read(REDUCTIONS), ["Model", "Category"], [(m, c) for m in MITIGATIONS for c in CATEGORIES],
        [f"{prefix}Weighted_{metric}_Gap{suffix}"
         for metric in ("TPR", "FPR")
         for prefix, suffix in (("Baseline_", ""), ("Model_", ""), ("", "_Reduction"))],
    )
    save(relative_reductions(reductions), "10_weighted_gap_reductions")
    save(forest(intervals[0], "Ordinary paired bootstrap · unweighted improvements",
                "95% percentile intervals; shared participant resamples within demographic groups.",
                True, (-20, 50)), "11_paired_bootstrap_intervals")
    save(forest(intervals[1], "Paired survey-design intervals · weighted improvements",
                "Approximate 95% projection intervals using NHANES weights, strata and PSUs.",
                True, (-60, 80)), "12_paired_survey_intervals")
    save(forest(intervals[2], "Exploratory survey-design intervals · individual weighted gaps",
                "Approximate 95% intervals conditional on the observed highest- and lowest-rate groups.",
                False, (0, 80)), "13_individual_survey_gap_intervals")
    save(tradeoffs(performance, gaps), "14_recall_tpr_gap_tradeoffs")
    print(f"Saved 14 PNG/PDF figure pairs to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
