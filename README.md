# Fair Machine Learning for Early Cardiovascular Disease Risk Prediction Across Demographic Groups

CSIT 696 research using the **NHANES 2013–2018** public-use survey data (2013–2014, 2015–2016, and 2017–2018).

## Research question
To what extent can fairness-aware machine-learning techniques reduce disparities across sex and racial/ethnic groups in cardiovascular disease prediction using NHANES data while maintaining overall predictive performance?

## Outcome
Combined self-reported CVD history among adults aged 20+: `MCQ160B` (heart failure), `MCQ160C` (coronary heart disease), `MCQ160D` (angina), `MCQ160E` (heart attack), `MCQ160F` (stroke). Label 1 if any is Yes (code 1), 0 only if all five are No (code 2), otherwise missing. This is prevalent disease history, **not observed future CVD incidence**.

## Data
Download eight components from each cycle: `DEMO`, `MCQ`, `BMX`, `BPX`, `TCHOL`, `DIQ`, `SMQ`, and `HDL`. File suffixes are `_H` (2013–2014), `_I` (2015–2016), and `_J` (2017–2018): **24 original XPT files** in `data/raw/`.

Official CDC catalog: https://wwwn.cdc.gov/nchs/nhanes/search/DataPage.aspx?Cycle=2017-2018

## Download
```bash
python scripts/download_nhanes.py
```

Merge component files within each cycle on participant ID `SEQN`, harmonize variables, then concatenate cycles. Verify outcome/predictor compatibility, missingness, and demographic subgroup sample sizes before modeling. Account for NHANES complex survey design and appropriately combined weights for population inference.

## Planned analysis
Baseline Logistic Regression and Random Forest; ROC-AUC, precision, recall, F1; fairness across sex and race/ethnicity with Equal Opportunity Difference and false-positive-rate differences; reweighting or resampling as mitigation.
