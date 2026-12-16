"""Part E task 5: drift of the model inputs, reference = data/train.csv.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_drift.py
"""
import pandas as pd

from mlops.drift import drift_table, shifted_copy
from src.report_utils import md_table, write_auto_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
shifted, relabelled, target = shifted_copy(test)
print(f"Missing weather: train {int(train.weather.isna().sum())} of {len(train)}, test {int(test.weather.isna().sum())} "
      f"of {len(test)} | heavy_rain in test {int((test.weather == 'heavy_rain').sum())} -> {target} after relabelling "
      f"{relabelled} rows")
a, b = drift_table(train, test), drift_table(train, shifted)
print("(a) train vs test\n" + a.round(4).to_string(index=False))
print("(b) train vs shifted test\n" + b.round(4).to_string(index=False))
assert (a["PSI"] <= 0.2).all(), "unexpected drift between train and test"
assert b.loc[b.feature == "distance_km", "PSI"].iloc[0] > 0.2
write_auto_section(REPORT, "drift", "\n\n".join([
    f"Reference: `data/train.csv` ({len(train)} rows; {int(train.weather.isna().sum())} with missing weather). "
    f"Shifted copy of the test set: `distance_km` + 4, and {relabelled} randomly chosen non-heavy-rain rows "
    f"(missing weather included; seed 42) relabelled `heavy_rain`, so heavy_rain goes from "
    f"{int((test.weather == 'heavy_rain').sum())} to {target} of {len(test)} rows (25%).",
    "**(a) train vs test**", md_table(a),
    "**(b) train vs shifted test**", md_table(b),
]))
