import pandas as pd

df = pd.read_sas("data/raw/DEMO_J.XPT")

print("Total participants:", len(df))
print("Total columns:", len(df.columns))

display(df.head(10))