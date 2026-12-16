"""Part E task 6: fairness by city and the human-oversight bands for cancel risk.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_responsible_ai.py
"""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.report_utils import md_table, write_auto_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
FN_COST, MSG_COST, CALL_COST = 120, 15, 60   # INR; a human call is assumed to cost 4x an automated message
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
pipe = joblib.load("models/cancel_pipeline.joblib")
thr = json.load(open("models/cancel_threshold.json"))["threshold"]

# ------------------------------ (i) fairness ------------------------------
test = test.assign(prob=pipe.predict_proba(test)[:, 1])
test["flag"] = (test.prob >= thr).astype(int)
rows = []
for city, g in test.groupby("city"):
    pos, neg = g[g.cancelled == 1], g[g.cancelled == 0]
    rows.append({"city": city, "orders": len(g), "cancellations": len(pos), "selection rate": g.flag.mean(),
                 "TPR (recall)": pos.flag.mean(), "FPR": neg.flag.mean(),
                 "precision": g.loc[g.flag == 1, "cancelled"].mean()})
fair = pd.DataFrame(rows)
dpd = fair["selection rate"].max() - fair["selection rate"].min()
eod = fair["TPR (recall)"].max() - fair["TPR (recall)"].min()
ratio = fair["selection rate"].min() / fair["selection rate"].max()
print(fair.round(4).to_string(index=False))
print(f"Demographic parity difference {dpd:.4f} | equal-opportunity difference {eod:.4f} | selection ratio "
      f"{ratio:.4f} ({'FLAGGED (< 0.80)' if ratio < 0.8 else 'not flagged'})")

# ------------------------- (iv) human-oversight bands -------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(clone(pipe), train, train.cancelled, cv=skf, method="predict_proba")[:, 1]
y = train.cancelled.to_numpy()
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)


def sweep_cost(fp_cost):
    costs = [(FN_COST * ((oof < t) & (y == 1)).sum() + fp_cost * ((oof >= t) & (y == 0)).sum()) / len(y) * 1000
             for t in grid]
    return float(grid[int(np.argmin(costs))])


t_low = sweep_cost(MSG_COST)    # = the saved Stage 2 threshold
t_high = sweep_cost(CALL_COST)  # same sweep, priced for a human call
assert abs(t_low - thr) < 1e-9
bands = [("low", 0.0, t_low, "no action"), ("medium", t_low, t_high, "proactive confirmation message"),
         ("high", t_high, 1.01, "human support call")]
band_rows = []
for name, lo, hi, action in bands:
    m = (oof >= lo) & (oof < hi)
    n, cancels = int(m.sum()), int(y[m].sum())
    cost = {"no action": FN_COST * cancels, "proactive confirmation message": MSG_COST * n,
            "human support call": CALL_COST * n}[action]
    band_rows.append({"band": name, "P(cancel) range": f"[{lo:.2f}, {min(hi, 1):.2f})", "action": action,
                      "orders per 1,000": 1000 * n / len(y), "cancellations per 1,000": 1000 * cancels / len(y),
                      "cancel rate in band": cancels / n if n else 0.0,
                      "cost implication (INR per 1,000 orders)": 1000 * cost / len(y)})
oversight = pd.DataFrame(band_rows)
print(f"Oversight bands: low < {t_low:.2f} <= medium < {t_high:.2f} <= high")
print(oversight.round(2).to_string(index=False))

write_auto_section(REPORT, "fairness", "\n\n".join([
    f"Cancel-risk model on the test set at the chosen threshold **{thr:.2f}**.", md_table(fair),
    "| measure | value |\n|---|---|\n"
    f"| demographic parity difference (max - min selection rate) | {dpd:.4f} |\n"
    f"| equal-opportunity difference (max - min TPR) | {eod:.4f} |\n"
    f"| selection ratio (min / max selection rate) | {ratio:.4f} ({'flagged: below 0.80' if ratio < 0.8 else 'not flagged'}) |",
]))
write_auto_section(REPORT, "oversight", "\n\n".join([
    f"Band edges come from the Stage 2 cost sweep on training out-of-fold probabilities: **{t_low:.2f}** is the "
    f"cost-optimal threshold when a flag triggers an INR {MSG_COST} confirmation message (the saved threshold), and "
    f"**{t_high:.2f}** is the cost-optimal threshold of the same sweep when the flag triggers a human call, assumed "
    f"to cost INR {CALL_COST}. A missed cancellation costs INR {FN_COST}. Volumes are per 1,000 orders (training "
    f"out-of-fold predictions, no test data).",
    md_table(oversight, floatfmt="{:.2f}"),
]))
