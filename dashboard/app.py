"""Local interactive research companion for the NHANES evaluation."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import research_data as rd

TITLE = "Fairness-Aware Machine Learning for Self-Reported Cardiovascular Disease History Using NHANES 2013–2018"
LABELS = {"ROC_AUC": "ROC-AUC", "F1": "F1 score"}
GAP_COLUMNS = {"TPR_Gap": "TPR", "FPR_Gap": "FPR"}

st.set_page_config(page_title="NHANES CVD Fairness | Group 12", layout="wide")


def chart(figure, key):
    figure.update_layout(template="plotly_white", margin=dict(l=12, r=12, t=48, b=24),
                         font=dict(color="#182e47"),
                         legend=dict(title_text="", orientation="h", x=0, xanchor="left",
                                     y=-0.23, yanchor="top"))
    st.plotly_chart(figure, key=key, config={"displaylogo": False}, width="stretch")


def show_table(frame, key):
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button("Download table (CSV)", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"{key}.csv", mime="text/csv", key=f"download-{key}",
                       on_click="ignore")


def labeled(frame):
    return frame.replace({"Model": rd.NAMES, "Reference_Model": rd.NAMES,
                          "Category": {"Race": "Race/ethnicity"}})


def weighted_selector(key):
    return st.radio("Evaluation", ["Unweighted", "Survey-weighted"], horizontal=True,
                    key=f"{key}-weight") == "Survey-weighted"


def models(key, options=None):
    options = list(rd.MODELS) if options is None else options
    selected = st.multiselect("Models", options, default=options, format_func=rd.NAMES.get,
                              key=f"{key}-models")
    if not selected:
        st.info("Select at least one model to view results.")
    return selected


def cards(items):
    for column, (name, value) in zip(st.columns(len(items)), items.items()):
        column.metric(name, f"{value:,}" if isinstance(value, (int, np.integer)) else value, border=True)


def bar(data, *, x, y, title, key, color=None, facet=None, hover=None):
    fig = px.bar(data, x=x, y=y, color=color, facet_col=facet, barmode="group",
                 title=title, color_discrete_map=rd.COLORS, hover_data=hover)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    chart(fig, key)


def findings_text():
    performance = rd.performance(False).set_index("Model")
    weighted = rd.improvements(True)
    rw = weighted.loc[(weighted.Model == "Reweighted Logistic Regression") & (weighted.Category == "Race")].iloc[0]
    rs = weighted.loc[(weighted.Model == "Resampled Logistic Regression") & (weighted.Category == "Race")].iloc[0]
    rf = performance.loc[rd.RF]
    removed = rd.gaps(True).query("Category == 'Race'").set_index("Model")
    rf_removed = "Random Forest Without Sensitive Attributes"
    st.markdown(f"""
- **Reweighting and resampling reduced observed disparities.** Their weighted race/ethnicity TPR gaps
  fell by **{rw['TPR reduction (pp)']:.2f} pp** and **{rs['TPR reduction (pp)']:.2f} pp**, respectively,
  versus baseline logistic regression.
- **Accuracy masked missed CVD-history cases.** Baseline random forest had **{rf.Accuracy:.1%} accuracy**
  and **{rf.Recall:.1%} recall** in the unweighted test evaluation.
- **Removing sex and race left measurable disparities.** Random forest without those predictors
  still had a **{100 * removed.loc[rf_removed, 'TPR_Gap']:.2f} pp** weighted race/ethnicity TPR gap.
  Other predictors can retain demographic associations.
""")


def overview():
    st.title("NHANES CVD Fairness")
    st.markdown(f"**{TITLE}**")
    st.caption("Montclair State University · CSIT 696 – Research Method in Computing · Group 12")
    st.markdown("The study asks how classification errors differ by sex and race/ethnicity, "
                "and how three mitigation strategies change those errors. Overall accuracy can obscure "
                "missed cases and uneven subgroup performance.")
    st.caption("MEC stands for Mobile Examination Center. Eligible test participants had usable MEC examination weights.")
    counts = rd.cohort()
    cards({key: counts[key] for key in ("Adults", "Training", "Test", "MEC eligible")} | {"Models": len(rd.MODELS)})
    diagram = rd.ROOT / "figures/final_all_models/01_cohort_flow.png"
    if diagram.is_file():
        st.image(str(diagram), width=760)
    else:
        st.warning("The saved cohort flow image is unavailable. The counts above come from the saved CSVs.")
    st.subheader("Data and methodology")
    st.write("NHANES pools three two-year cycles from 2013 through 2018. The cohort comprises adults aged 20 or older. "
             "The outcome is a report of prior heart failure, coronary heart disease, angina, heart attack, or stroke.")
    st.write("Six fixed models were compared on one stratified 80/20 split. Preprocessing was fitted on training data. "
             "Mitigations included intersectional reweighting, resampling, and removing sex and race from predictors. "
             "The study compares subgroup true-positive and false-positive rates, including a survey-weighted analysis.")
    st.subheader("Main findings")
    findings_text()


def distribution(distributions, field, label, key, horizontal=False):
    data = distributions.loc[distributions.Field.eq(field), ["Bin", "Participants"]].rename(columns={"Bin": label})
    if data.empty or not data.Participants.sum():
        st.info(f"No observed values for {label} in this selection.")
        return
    if horizontal:
        fig = px.bar(data, x="Participants", y=label, orientation="h", title=label, height=340)
        fig.update_yaxes(title_text="", autorange="reversed", automargin=True)
        chart(fig, key)
    else:
        bar(data, x=label, y="Participants", title=label, key=key)


def explorer():
    st.title("Dataset Explorer")
    st.caption("Prepared adult cohort · aggregate counts and distributions")
    summary = rd.aggregate("explorer_summary").set_index("Cohort")
    selection = st.selectbox("Cohort", summary.index)
    st.caption("Choose one age, sex, or race/ethnicity group at a time from the saved aggregate tables.")
    row = summary.loc[selection]
    distributions = rd.aggregate("explorer_distributions").loc[lambda d: d.Cohort.eq(selection)]
    prev = 100 * row["CVD cases"] / row.Labeled
    weighted_prev = row["Weighted prevalence (%)"]
    cards({"Participants": int(row.Participants), "Known CVD history status": int(row.Labeled),
           "Unweighted prevalence": f"{prev:.1f}%", "MEC-weighted prevalence": f"{weighted_prev:.1f}%"})
    st.caption(f"Prevalence excludes unknown outcomes. Weighted prevalence uses "
               f"{int(row['MEC denominator']):,} eligible labeled participants. The two denominators can differ.")
    tabs = st.tabs(["Demographics", "CVD history", "Health predictors", "Missing values"])
    with tabs[0]:
        distribution(distributions, "RIDAGEYR", "Age (years)", "age-dist")
        distribution(distributions, "Sex", "Sex", "sex-dist")
        distribution(distributions, "Race/ethnicity", "Race/ethnicity", "race-dist", horizontal=True)
    with tabs[1]:
        table = pd.DataFrame({"Outcome": ["No CVD history", "CVD history", "Unknown"],
                              "Participants": row[["Non-CVD cases", "CVD cases", "Unknown"]].astype(int).to_numpy()})
        bar(table, x="Outcome", y="Participants", title="CVD history class balance", key="classes")
        prevalence = pd.DataFrame({"Evaluation": ["Unweighted", "MEC-weighted"],
                                   "Denominator": [int(row.Labeled), int(row["MEC denominator"])],
                                   "CVD history prevalence (%)": [prev, weighted_prev]})
        bar(prevalence, x="Evaluation", y="CVD history prevalence (%)", title="CVD history prevalence",
            key="prevalence", hover=["Denominator"])
        show_table(prevalence.round(3), "cohort_prevalence")
    with tabs[2]:
        feature = st.selectbox("Predictor", list(rd.PREDICTORS), format_func=rd.PREDICTORS.get)
        distribution(distributions, feature, rd.PREDICTORS[feature], "predictor-dist")
    with tabs[3]:
        missing = rd.aggregate("explorer_missing").loc[lambda d: d.Cohort.eq(selection), ["Field", "Missing"]]
        missing = missing.rename(columns={"Field": "Predictor"})
        missing["Predictor"] = missing.Predictor.replace(rd.PREDICTORS)
        missing["Missing (%)"] = 100 * missing.Missing / row.Participants
        bar(missing, x="Predictor", y="Missing (%)", title="Missing predictor values", key="missing",
            hover=["Missing"])
        show_table(missing.round(3), "missing_predictors")


def performance_table(weighted, selected):
    table = rd.performance(weighted).loc[lambda d: d.Model.isin(selected), ["Model", *rd.METRICS]]
    table[rd.METRICS] *= 100
    return labeled(table).rename(columns={m: f"{LABELS.get(m, m)} (%)" for m in rd.METRICS})


def performance():
    st.title("Model Performance")
    weighted = weighted_selector("perf")
    selected = models("perf")
    if not selected:
        return
    table = performance_table(weighted, selected)
    counts = rd.cohort()
    participants = counts["MEC eligible" if weighted else "Test"]
    cases = counts["MEC test cases" if weighted else "Test cases"]
    st.write(f"Among {participants:,} evaluated participants, {cases:,} reported CVD history. "
             "Correctly classifying the larger negative class can yield high accuracy while missing many positive cases.")
    scatter = px.scatter(table, x="Accuracy (%)", y="Recall (%)", color="Model", symbol="Model",
                         color_discrete_map=rd.COLORS, title="Accuracy versus recall", height=460)
    scatter.update_traces(marker_size=12)
    chart(scatter, "accuracy-recall")
    metric = st.selectbox("Performance metric", table.columns.drop("Model"), key="performance-metric")
    scores = px.bar(table, x=metric, y="Model", color="Model", orientation="h", title="Predictive performance",
                    color_discrete_map=rd.COLORS, range_x=[0, 100], height=350)
    scores.update_layout(showlegend=False)
    scores.update_yaxes(title_text="", autorange="reversed", automargin=True)
    chart(scores, "performance")
    show_table(table.round(3), "weighted_performance" if weighted else "unweighted_performance")
    chosen = st.selectbox("Confusion matrix model", selected, format_func=rd.NAMES.get)
    matrix, _ = rd.diagnostics(chosen, weighted)
    labels = ["No CVD history", "CVD history"]
    st.caption("Cells show sums of MEC weights." if weighted else "Cells show observed participant counts.")
    hm = go.Figure(go.Heatmap(z=matrix, x=labels, y=labels, colorscale="Blues",
                              texttemplate="%{z:,.1f}" if weighted else "%{z:,.0f}",
                              hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:,.2f}<extra></extra>"))
    hm.update_layout(title=f"Confusion matrix · {rd.NAMES[chosen]}", xaxis_title="Predicted", yaxis_title="Actual")
    hm.update_yaxes(autorange="reversed")
    chart(hm, "confusion")
    roc = go.Figure()
    unavailable = []
    for model in selected:
        _, curve = rd.diagnostics(model, weighted)
        name, _, color = rd.MODELS[model]
        if curve is None:
            unavailable.append(name)
        else:
            roc.add_scatter(x=100 * curve[0], y=100 * curve[1], name=name, mode="lines", line_color=color)
    if unavailable:
        st.info(f"ROC curve unavailable for {', '.join(unavailable)}.")
    if roc.data:
        roc.add_shape(type="line", x0=0, x1=100, y0=0, y1=100, line=dict(color="#94a3b8", dash="dash"))
        roc.update_layout(title="ROC curves from aggregate test results", xaxis_title="FPR (%)",
                          yaxis_title="TPR (%)", height=460)
        chart(roc, "roc")


def long_gaps(weighted, selected):
    table = labeled(rd.gaps(weighted).loc[lambda d: d.Model.isin(selected)])
    table = table.melt(id_vars=["Model", "Category"], value_vars=list(GAP_COLUMNS),
                       var_name="Rate", value_name="Gap (pp)")
    table["Rate"] = table.Rate.map(GAP_COLUMNS)
    table["Gap (pp)"] *= 100
    return table


def fairness():
    st.title("Fairness Analysis")
    st.write("A gap is the highest subgroup rate minus the lowest. TPR measures case detection; "
             "FPR measures false alarms. Percentage points (pp) measure the difference between two percentages. "
             "Each gap describes one aspect of model behavior.")
    weighted = weighted_selector("fair")
    category = st.selectbox("Demographic category", ["Race/ethnicity", "Sex"], key="fair-category")
    selected = models("fair")
    if not selected:
        return
    table = long_gaps(weighted, selected).loc[lambda d: d.Category.eq(category)]
    bar(table, x="Rate", y="Gap (pp)", color="Model", title=f"{category} gaps", key="fairness-gaps")
    show_table(table.round(3), "fairness_gaps")
    changes = labeled(rd.improvements(weighted).loc[
        lambda d: d.Model.isin(selected) & d.Model.ne(d.Reference_Model)
    ]).loc[lambda d: d.Category.eq(category)]
    if not changes.empty:
        st.subheader("Change relative to the corresponding baseline")
        st.caption("Positive reductions indicate a smaller gap. Relative reductions express the change as a share "
                   "of the baseline gap and are undefined when that gap is zero.")
        comparison = []
        for rate in ("TPR", "FPR"):
            comparison.append(changes[["Model", "Reference_Model", "Category"]].assign(
                Rate=rate,
                **{"Baseline gap (pp)": changes[f"Baseline_{rate}_Gap"] * 100,
                   "Mitigation gap (pp)": changes[f"Model_{rate}_Gap"] * 100,
                   "Absolute reduction (pp)": changes[f"{rate} reduction (pp)"],
                   "Relative reduction (%)": changes[f"{rate} reduction (%)"]},
            ))
        show_table(pd.concat(comparison, ignore_index=True).round(3), "gap_reductions")
    else:
        st.info("Select a mitigation model to see baseline reductions.")
    trade = table.query("Rate == 'TPR'").merge(performance_table(weighted, selected)[["Model", "Recall (%)"]], on="Model")
    fig = px.scatter(trade, x="Gap (pp)", y="Recall (%)", color="Model", symbol="Model",
                     color_discrete_map=rd.COLORS, title=f"Recall versus {category.lower()} TPR gap")
    fig.update_traces(marker_size=11)
    chart(fig, "tradeoffs")


def subgroup():
    st.title("Individual Subgroup Analysis")
    weighted = weighted_selector("sub")
    category = st.radio("Demographic category", ["Sex", "Race/ethnicity"], horizontal=True, key="sub-category")
    rate = st.radio("Rate to plot", ["TPR", "FPR"], horizontal=True, key="sub-rate")
    selected = models("sub")
    if not selected:
        return
    raw = "Sex" if category == "Sex" else "Race"
    data = labeled(rd.subgroups(weighted).loc[lambda d: d.Category.eq(raw) & d.Model.isin(selected)])
    groups = st.multiselect("Subgroups", sorted(data.Group.unique()), default=sorted(data.Group.unique()), key=f"groups-{raw}")
    data = data.loc[data.Group.isin(groups)].copy()
    if data.empty:
        st.info("Select at least one subgroup.")
        return
    counts = ["Participants", "CVD_Cases", "Non_CVD_Cases"]
    case_column = "CVD_Cases" if rate == "TPR" else "Non_CVD_Cases"
    case_label = "positive-case" if rate == "TPR" else "negative-case"
    st.warning(f"The smallest displayed {case_label} count is {data[case_column].min():,}. "
               "Rates based on a small denominator can change substantially with a few cases. "
               "Counts describe actual participants in both evaluation modes.")
    data[["TPR", "FPR"]] *= 100
    data = data.rename(columns={"TPR": "TPR (%)", "FPR": "FPR (%)"})
    row_by_group = {group: row for row, group in enumerate(groups)}
    # Offset dots within each subgroup row so nearby model rates remain visible.
    offsets = dict(zip((rd.NAMES[model] for model in selected),
                       np.linspace(-0.28, 0.28, len(selected)) if len(selected) > 1 else [0]))
    dots = data.assign(Plot_row=data.Group.map(row_by_group) + data.Model.map(offsets))
    fig = px.scatter(dots, x=f"{rate} (%)", y="Plot_row", color="Model", symbol="Model",
                     color_discrete_map=rd.COLORS, hover_name="Group",
                     hover_data={"Plot_row": False, "Group": False, **dict.fromkeys(counts, True)},
                     title=f"{category} subgroup {rate}")
    fig.update_traces(marker_size=8)
    fig.update_xaxes(title_text="", range=[0, 100], ticksuffix="%")
    fig.update_yaxes(title=None, tickmode="array", tickvals=list(row_by_group.values()),
                     ticktext=[group.replace("Non-Hispanic ", "Non-Hispanic<br>")
                               .replace("Other / Multiracial", "Other /<br>Multiracial") for group in groups],
                     range=[len(groups) - 0.5, -0.5], automargin=True)
    fig.update_layout(height=max(350, 90 + 72 * len(groups)))
    chart(fig, "subgroup-rates")
    show_table(data[["Model", "Group", *counts, "TPR (%)", "FPR (%)"]].round(3), "subgroups")


def survey():
    st.title("Survey-Weighted Results")
    counts = rd.cohort()
    cards({"Original test cohort": counts["Test"], "MEC-eligible test cohort": counts["MEC eligible"],
           "Excluded from weighted evaluation": counts["Excluded"]})
    st.write("NHANES Mobile Examination Center (MEC) weights account for unequal selection probabilities, "
             "examination nonresponse, and calibration. "
             "Pooling three two-year cycles gives **WTMEC6YR = WTMEC2YR / 3**. The original evaluation requires a finite "
             "six-year weight greater than 1e-10.")
    st.caption(f"Unweighted results cover all {counts['Test']:,} original test participants. Survey-weighted results "
               f"use the {counts['MEC eligible']:,} MEC-eligible test participants. Comparisons reflect both "
               "the eligible subset and the weighting.")
    selected = models("survey")
    if not selected:
        return
    evaluations = ((False, "Unweighted", counts["Test"]), (True, "Survey-weighted", counts["MEC eligible"]))
    scores = pd.concat([performance_table(w, selected).assign(Evaluation=label, Participants=n)
                        for w, label, n in evaluations])
    metric = st.selectbox("Performance metric", [f"{LABELS.get(m, m)} (%)" for m in rd.METRICS])
    bar(scores, x="Evaluation", y=metric, color="Model", title="Performance by evaluation",
        key="survey-perf", hover=["Participants"])
    show_table(scores.round(3), "survey_performance_comparison")
    gaps = pd.concat([long_gaps(w, selected).assign(Evaluation=label, Participants=n)
                      for w, label, n in evaluations])
    choice = st.selectbox("Fairness metric", ["TPR", "FPR"], key="survey-gap-metric")
    bar(gaps.loc[gaps.Rate.eq(choice)], x="Evaluation", y="Gap (pp)", color="Model", facet="Category",
        title=f"{choice} gaps by evaluation", key="survey-gaps", hover=["Participants"])
    show_table(gaps.round(3), "survey_gap_comparison")


def uncertainty_summary():
    ordinary = rd.result(rd.CI_FILES["Ordinary paired bootstrap"])
    survey_data = rd.result(rd.CI_FILES["Paired survey design"])
    positive = ordinary.CI_Lower.gt(0).sum()
    includes = (survey_data.CI_Lower.le(0) & survey_data.CI_Upper.ge(0)).sum()
    st.info(f"**{positive} of {len(ordinary)}** ordinary paired bootstrap intervals were entirely above zero. "
            f"**{includes} of {len(survey_data)}** paired survey-design intervals included zero.")


def limitations():
    st.markdown("""
- Some subgroups have few CVD-history cases. Weighted rates can be sensitive to a few observations.
- Ordinary bootstrap intervals are unadjusted across the model and metric comparisons. Survey projection
  adjusts across possible extreme-group contrasts within a comparison.
- Models, thresholds, and the original split are fixed. Both analyses reuse the same held-out cohort,
  and this study lacks external validation.
- The outcome depends on self-report and can be affected by recall and access to diagnosis.
  This dashboard describes classification of recorded CVD history in a research cohort.
""")


def intervals():
    st.title("Confidence Interval Analysis")
    uncertainty_summary()
    method = st.selectbox("Uncertainty method", list(rd.CI_FILES))
    paired = method != "Individual weighted gaps"
    descriptions = {
        "Ordinary paired bootstrap": "Unweighted percentile intervals from 5,000 shared participant resamples within demographic groups.",
        "Paired survey design": "Approximate weighted projection intervals use shared PSU contributions and allow the extreme groups to differ.",
        "Individual weighted gaps": "Exploratory weighted Taylor intervals hold observed extreme groups fixed and describe individual gaps.",
    }
    st.write(descriptions[method])
    if paired:
        st.caption("Improvement = baseline gap minus mitigation gap, in percentage points (pp). "
                   "Positive values indicate a smaller gap.")
    data = rd.result(rd.CI_FILES[method])
    selected = models("ci-" + method, [model for model in rd.MODELS if model in set(data.Model)])
    category = st.selectbox("Demographic category", ["Both", "Sex", "Race/ethnicity"], key="ci-category")
    metric = st.selectbox("Rate", ["Both", "TPR", "FPR"], key="ci-metric")
    data = labeled(data.loc[data.Model.isin(selected)])
    if category != "Both":
        data = data.loc[data.Category.eq(category)]
    if metric != "Both":
        data = data.loc[data.Metric.eq(metric)]
    if data.empty:
        st.info("Select a model to view intervals.")
        return
    point = "Improvement" if paired else "Gap"
    cols = ([point, "Baseline_Gap", "Mitigation_Gap"] if paired else [point]) + ["CI_Lower", "CI_Upper"]
    data[cols] *= 100
    short_models = {
        "Baseline LR": "Base LR", "Baseline RF": "Base RF",
        "Reweighted LR": "RW LR", "Resampled LR": "RS LR",
        "LR without sex/race": "LR excl.", "RF without sex/race": "RF excl.",
    }
    categories = data.Category.replace({"Race/ethnicity": "Race/ethn."})
    ticks = categories + " " + data.Metric + " · " + data.Model.map(short_models)
    data = data.assign(Plot_Row=range(len(data)))
    fig = go.Figure()
    for model, rows in data.groupby("Model", sort=False):
        hover_labels = rows.Category + " · " + rows.Metric + " · " + model
        if paired:
            hover_labels = hover_labels + " vs " + rows.Reference_Model
        x, y = [], []
        for lo, hi, row in zip(rows.CI_Lower, rows.CI_Upper, rows.Plot_Row):
            x.extend([lo, hi, None])
            y.extend([row, row, None])
        fig.add_scatter(x=x, y=y, mode="lines", line=dict(color=rd.COLORS[model], width=2),
                        legendgroup=model, showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=rows[point], y=rows.Plot_Row, mode="markers", name=model,
                        legendgroup=model, marker=dict(color=rd.COLORS[model], size=9), text=hover_labels,
                        customdata=rows[["CI_Lower", "CI_Upper"]],
                        hovertemplate="%{text}<br>Estimate %{x:.2f} pp<br>95% CI [%{customdata[0]:.2f}, %{customdata[1]:.2f}] pp<extra></extra>")
    if paired:
        fig.add_vline(x=0, line_dash="dash", line_color="#445872")
    fig.update_layout(height=max(420, 27 * len(data) + 160), xaxis_title=f"{point} (pp)",
                      title="95% confidence intervals", legend_groupclick="togglegroup")
    fig.update_yaxes(tickvals=data.Plot_Row, ticktext=ticks, tickfont_size=11,
                     range=[len(data) - 0.5, -0.5], automargin=True)
    chart(fig, "forest")
    extra = ["Reference_Model", "Includes_Zero"] if paired else ["Highest_Group", "Lowest_Group"]
    extra += [col for col in ("Valid_Replicates", "Design_DF") if col in data]
    show_table(data[["Model", "Category", "Metric", *extra, *cols]].rename(
        columns={col: col.replace("_", " ") + " (pp)" for col in cols}).round(3), "confidence_intervals")
    limitations()


def findings():
    st.title("Research Findings and Limitations")
    findings_text()
    uncertainty_summary()
    st.write("MEC weighting changes how participants contribute to the estimates and limits the analysis to eligible "
             "exam participants. Individual-gap intervals and paired improvement intervals answer different questions.")
    st.subheader("Interpretation")
    limitations()
    st.subheader("Future research")
    st.write("Evaluate the fixed workflow on an independent cohort, check sensitivity to missing data and outcome definitions, "
             "and prespecify fairness comparisons before analysis. Larger subgroup samples would improve precision.")
    st.markdown("**Conclusion.** Several mitigations narrowed observed gaps on the held-out cohort. "
                "The paired survey-design intervals all included zero, so the weighted analysis did not establish "
                "that any observed reduction was statistically distinguishable from zero.")


PAGES = {
    "Research Overview": overview, "Dataset Explorer": explorer, "Model Performance": performance,
    "Fairness Analysis": fairness, "Individual Subgroup Analysis": subgroup, "Survey-Weighted Results": survey,
    "Confidence Interval Analysis": intervals, "Research Findings and Limitations": findings,
}
st.sidebar.title("NHANES Research")
st.sidebar.caption("Montclair State University · Group 12")
page = st.sidebar.radio("Navigate", list(PAGES))
st.sidebar.markdown("**CSIT 696** · 2013–2018")
try:
    PAGES[page]()
except FileNotFoundError as error:
    st.error(f"Required project file is missing: {error.filename or error}")
except (KeyError, ValueError, OSError) as error:
    st.error(f"Unable to display this section from the saved project files: {error}")
