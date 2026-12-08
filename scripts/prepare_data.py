
from pathlib import Path
import numpy as np
import pandas as pd

# Project folders
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

CYCLES = {"2013-2014": "H", "2015-2016": "I", "2017-2018": "J"}

CVD_COLUMNS = [
    "MCQ160B", "MCQ160C", "MCQ160D",
    "MCQ160E", "MCQ160F"
]

HEALTH_VARIABLES = {
    "BMX": ["BMXBMI"],
    "BPX": [
        "BPXSY1", "BPXSY2", "BPXSY3",
        "BPXDI1", "BPXDI2", "BPXDI3"
    ],
    "TCHOL": ["LBXTC"],
    "HDL": ["LBDHDD"],
    "DIQ": ["DIQ010"],
    "SMQ": ["SMQ020", "SMQ040"]
}


def load_component(name, suffix):
    path = RAW / f"{name}_{suffix}.XPT"
    return pd.read_sas(path, encoding="infer")


def prepare_cycle(cycle_name, suffix):
    demo = load_component("DEMO", suffix)
    mcq = load_component("MCQ", suffix)

    # Adults aged 20 or older
    demo = demo[demo["RIDAGEYR"] >= 20].copy()

    # Create self-reported CVD history outcome
    answers = mcq[CVD_COLUMNS]
    mcq["CVD_History"] = np.select(
        [
            answers.eq(1).any(axis=1),
            answers.eq(2).all(axis=1)
        ],
        [1, 0],
        default=np.nan
    )

    columns = [
        "SEQN", "RIDAGEYR", "RIAGENDR",
        "RIDRETH3", "WTMEC2YR",
        "SDMVPSU", "SDMVSTRA"
    ]

    data = demo[columns].merge(
        mcq[["SEQN", "CVD_History"]],
        on="SEQN",
        how="left",
        validate="one_to_one"
    )

    for component, variables in HEALTH_VARIABLES.items():
        component_df = load_component(component, suffix)

        data = data.merge(
            component_df[["SEQN"] + variables],
            on="SEQN",
            how="left",
            validate="one_to_one"
        )

    data["Survey_Cycle"] = cycle_name

    return data


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)

    datasets = []

    for cycle_name, suffix in CYCLES.items():
        data = prepare_cycle(cycle_name, suffix)
        datasets.append(data)
        print(f"{cycle_name}: {len(data)} adult participants")

    df = pd.concat(datasets, ignore_index=True)

    # Mean of available blood pressure readings
    df["Systolic_BP"] = df[
        ["BPXSY1", "BPXSY2", "BPXSY3"]
    ].mean(axis=1)

    df["Diastolic_BP"] = df[
        ["BPXDI1", "BPXDI2", "BPXDI3"]
    ].mean(axis=1)

    # Smoking status:
    # 0 = Never, 1 = Former, 2 = Current
    df["Smoking_Status"] = np.select(
        [
            df["SMQ020"].eq(2),
            df["SMQ020"].eq(1) & df["SMQ040"].eq(3),
            df["SMQ020"].eq(1) & df["SMQ040"].isin([1, 2])
        ],
        [0, 1, 2],
        default=np.nan
    )

    # Diabetes: 1 = Yes, 0 = No
    # Borderline (3), refused (7), unknown (9) remain missing
    df["Diabetes"] = df["DIQ010"].map({
        1: 1,
        2: 0
    })

    output_columns = [
        "SEQN", "Survey_Cycle",
        "RIDAGEYR", "RIAGENDR", "RIDRETH3",
        "WTMEC2YR", "SDMVPSU", "SDMVSTRA",
        "BMXBMI", "Systolic_BP", "Diastolic_BP",
        "LBXTC", "LBDHDD", "Diabetes",
        "Smoking_Status", "CVD_History"
    ]

    df = df[output_columns].copy()

    # Preserve missing outcomes for auditing.
    # We'll exclude them before modeling.
    output_path = PROCESSED / "nhanes_2013_2018_prepared.csv"
    df.to_csv(output_path, index=False)

    print("\nData preparation complete!")
    print("Dataset shape:", df.shape)
    print("\nCVD history distribution:")
    print(df["CVD_History"].value_counts(dropna=False))
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nSaved to:", output_path)


if __name__ == "__main__":
    main()
