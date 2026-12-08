# NHANES CVD history research dashboard

Montclair State University · CSIT 696 – Research Method in Computing · Group 12

## Install and launch

From the repository root, install the dashboard dependencies in the existing environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -r dashboard\requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address=127.0.0.1
```

Running from the repository root loads the light theme and navy sidebar. Open [http://127.0.0.1:8501](http://127.0.0.1:8501). Keep the terminal open while using the app. Press Ctrl+C to stop it.

## Navigation

| Page | What to explore |
|---|---|
| Research Overview | Cohort flow, study design and results |
| Dataset Explorer | Choose an age, sex, or race/ethnicity cohort and review aggregate distributions, prevalence, or missingness |
| Model Performance | Switch weighting modes, select models, and inspect scores, accuracy versus recall, confusion matrices and ROC curves |
| Fairness Analysis | Compare TPR/FPR gaps, corresponding-baseline reductions and recall trade-offs |
| Individual Subgroup Analysis | Select demographic categories, groups and models and review rates with actual case counts |
| Survey-Weighted Results | Compare weighted and unweighted metrics on the original and MEC-eligible evaluation samples |
| Confidence Interval Analysis | Compare the three uncertainty methods and filter forest plots by model, category and rate |
| Research Findings and Limitations | Review evidence, research scope and follow-up directions |

Tables with a download control export the displayed aggregate selection, with percentages and percentage points identified in column names. Plotly supports hover details, legend selection, zoom, and reset.

## Data sources

- `dashboard/aggregates/*.csv` supplies cohort totals, explorer distributions, confusion matrices, and ROC operating-rate coordinates. The exporter uses the saved local data and predictions. The app reads the aggregate exports only.
- `results/*_model_metrics.csv` and `results/all_models_weighted_performance.csv` supply saved scores. Unweighted overall FPR uses aggregate FP and TN counts for the two sex groups.
- `results/all_models_*fairness_gaps.csv`, `results/all_models_*improvements.csv`, `results/all_models_subgroup_fairness.csv`, and `results/all_models_weighted_subgroups.csv` supply comparisons and subgroup counts.
- The Step 6 paired bootstrap, paired survey-design, and individual survey-design interval CSVs supply all displayed confidence limits.
- `figures/final_all_models/01_cohort_flow.png` supplies the cohort diagram.

Keep these files in their repository locations. The app has no secrets or raw-data runtime dependency. The local research workspace maintains the exporter and its input files separately from the deployment snapshot.

## Streamlit Community Cloud

| Setting | Value |
|---|---|
| Repository | `jeet0740/cvd-fairness-research` |
| Branch | `main` |
| Main file path | `dashboard/app.py` |
| Python version | `3.13` |

Community Cloud starts the app from the repository root. Include `.streamlit/config.toml`, `dashboard/app.py`, `dashboard/research_data.py`, `dashboard/requirements.txt`, all six `dashboard/aggregates/` CSVs, and `figures/final_all_models/01_cohort_flow.png`. Include these aggregate results from `results/`:

- `baseline_model_metrics.csv`, `reweighted_model_metrics.csv`, `resampled_model_metrics.csv`, and `no_sensitive_model_metrics.csv`
- `all_models_weighted_performance.csv`
- `all_models_subgroup_fairness.csv` and `all_models_weighted_subgroups.csv`
- `all_models_fairness_gaps.csv` and `all_models_weighted_fairness_gaps.csv`
- `all_models_fairness_improvements.csv` and `all_models_weighted_improvements.csv`
- `all_models_paired_bootstrap_improvements.csv`, `all_models_survey_design_paired_improvements.csv`, and `all_models_survey_design_gap_intervals.csv`

Before publishing, verify the deployment commit excludes the two previously tracked prediction CSVs and the exploratory notebook with saved participant-level output. Keep the local copies for research. Ignore rules apply to untracked files and do not remove existing Git history. Keep raw/prepared data, participant-level predictions, sample dataset exports, credentials, the reference ZIP, and environments out of the deployable snapshot. Connect Streamlit to a GitHub account with access to this private repository, and review the app's sharing settings before sharing the URL.

## Three-minute demo

1. **0:00–0:35 · Overview.** Introduce the self-reported history outcome and point out the held-out versus MEC-eligible counts.
2. **0:35–1:20 · Model Performance.** Use the accuracy-versus-recall plot to show why high RF accuracy can coexist with missed cases. Switch evaluation modes.
3. **1:20–2:10 · Fairness Analysis.** Compare baseline LR with reweighted and resampled LR. Show the difference between percentage-point and relative reductions.
4. **2:10–3:00 · Confidence Interval Analysis.** Switch from ordinary paired bootstrap to paired survey design and discuss how the zero reference changes the interpretation.
