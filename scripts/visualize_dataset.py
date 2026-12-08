
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# Locate the project folders.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "nhanes_2013_2018_prepared.csv"
OUTPUT_FOLDER = PROJECT_ROOT / "figures" / "dataset_overview"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

# Load the prepared NHANES dataset.
df = pd.read_csv(DATA_FILE)

print(f"Loaded dataset: {len(df):,} participants, {len(df.columns)} columns")


# --------------------------------------------------
# Graph 1: Number of participants in each survey cycle
# --------------------------------------------------
cycle_counts = df["Survey_Cycle"].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(cycle_counts.index, cycle_counts.values, color="#377eb8")

ax.set_title("NHANES Participants by Survey Cycle", fontsize=15)
ax.set_xlabel("Survey Cycle")
ax.set_ylabel("Number of Participants")
ax.set_ylim(0, cycle_counts.max() * 1.15)

for bar in bars:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 50,
        f"{int(bar.get_height()):,}",
        ha="center",
        fontsize=11,
    )

fig.tight_layout()
fig.savefig(OUTPUT_FOLDER / "01_survey_cycles.png", dpi=200)
plt.close(fig)


# --------------------------------------------------
# Graph 2: Missing values in the dataset
# --------------------------------------------------
missing = df.isna().sum()
missing = missing[missing > 0].sort_values()

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(missing.index, missing.values, color="#e69f00")

ax.set_title("Missing Values by Variable", fontsize=15)
ax.set_xlabel("Number of Missing Records")
ax.set_xlim(0, missing.max() * 1.18)

for bar in bars:
    ax.text(
        bar.get_width() + 20,
        bar.get_y() + bar.get_height() / 2,
        f"{int(bar.get_width()):,}",
        va="center",
        fontsize=10,
    )

fig.tight_layout()
fig.savefig(OUTPUT_FOLDER / "02_missing_values.png", dpi=200)
plt.close(fig)


# --------------------------------------------------
# Graph 3: Sex distribution
# NHANES RIAGENDR: 1 = Male, 2 = Female
# --------------------------------------------------
sex_labels = {1: "Male", 2: "Female"}
sex_counts = df["RIAGENDR"].map(sex_labels).fillna("Unknown").value_counts()

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(sex_counts.index, sex_counts.values, color=["#4c78a8", "#f58518"])

ax.set_title("Participants by Sex", fontsize=15)
ax.set_ylabel("Number of Participants")
ax.set_ylim(0, sex_counts.max() * 1.15)

for bar in bars:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 100,
        f"{int(bar.get_height()):,}",
        ha="center",
        fontsize=11,
    )

fig.tight_layout()
fig.savefig(OUTPUT_FOLDER / "03_sex_distribution.png", dpi=200)
plt.close(fig)


# --------------------------------------------------
# Graph 4: Race/ethnicity distribution
# NHANES RIDRETH3 category codes
# --------------------------------------------------
race_labels = {
    1: "Mexican American",
    2: "Other Hispanic",
    3: "Non-Hispanic White",
    4: "Non-Hispanic Black",
    6: "Non-Hispanic Asian",
    7: "Other / Multiracial",
}

race_counts = (
    df["RIDRETH3"]
    .map(race_labels)
    .fillna("Unknown")
    .value_counts()
    .sort_values()
)

fig, ax = plt.subplots(figsize=(11, 6))
bars = ax.barh(race_counts.index, race_counts.values, color="#59a14f")

ax.set_title("Participants by Race/Ethnicity", fontsize=15)
ax.set_xlabel("Number of Participants")
ax.set_xlim(0, race_counts.max() * 1.15)

for bar in bars:
    ax.text(
        bar.get_width() + 35,
        bar.get_y() + bar.get_height() / 2,
        f"{int(bar.get_width()):,}",
        va="center",
        fontsize=10,
    )

fig.tight_layout()
fig.savefig(OUTPUT_FOLDER / "04_race_distribution.png", dpi=200)
plt.close(fig)


# --------------------------------------------------
# Export a readable sample of the actual dataset.
# Do not include participant IDs in the presentation.
# --------------------------------------------------
sample_columns = [
    "Survey_Cycle",
    "RIDAGEYR",
    "RIAGENDR",
    "RIDRETH3",
    "BMXBMI",
    "Systolic_BP",
    "Diastolic_BP",
    "LBXTC",
    "LBDHDD",
    "Diabetes",
    "Smoking_Status",
    "CVD_History",
]

sample = df[sample_columns].head(15).copy()

sample = sample.rename(
    columns={
        "RIDAGEYR": "Age",
        "RIAGENDR": "Sex",
        "RIDRETH3": "Race_Ethnicity",
        "BMXBMI": "BMI",
        "LBXTC": "Total_Cholesterol",
        "LBDHDD": "HDL_Cholesterol",
    }
)

sample["Sex"] = sample["Sex"].map(sex_labels)
sample["Race_Ethnicity"] = sample["Race_Ethnicity"].map(race_labels)

sample.to_csv(OUTPUT_FOLDER / "05_sample_dataset.csv", index=False)

print("\nSuccessfully created dataset overview files:")
for file in sorted(OUTPUT_FOLDER.iterdir()):
    print(file.relative_to(PROJECT_ROOT))

print("\nSurvey cycles:")
print(cycle_counts.to_string())

print("\nSex distribution:")
print(sex_counts.to_string())

print("\nRace/ethnicity distribution:")
print(race_counts.to_string())

print("\nDone!")
