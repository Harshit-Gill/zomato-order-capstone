"""Release gates (Part E task 3). Each gate returns (passed, reasons); the script exits
with a non-zero status if any gate fails, so a CI pipeline would stop the release.

Run from the repository root:
    PYTHONPATH=. python mlops/pipeline_gates.py                       # real training data
    PYTHONPATH=. python mlops/pipeline_gates.py --train <copy.csv>    # e.g. a deliberately broken copy
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

EXPECTED_FEATURES = 31      # columns after build_features + preprocessing (drop="first" one-hot)
MIN_MINORITY_SHARE = 0.05   # configurable: cancellations are naturally rare (about 6.5%)
ETA_IMPROVEMENT = 0.30      # ETA test RMSE must be at least 30% below the mean baseline
PR_AUC_MULTIPLE = 2.0       # cancel-risk PR-AUC must be at least twice the positive rate


def data_quality_gate(train: pd.DataFrame, cancel_pipe, min_minority: float = MIN_MINORITY_SHARE):
    reasons = []
    X = np.asarray(cancel_pipe[:-1].transform(train), dtype=float)   # the pipeline's own imputation
    names = list(cancel_pipe.named_steps["prep"].get_feature_names_out())
    if np.isnan(X).any():
        reasons.append(f"{int(np.isnan(X).sum())} missing values remain after the pipeline's imputation")
    if X.shape[1] != EXPECTED_FEATURES:
        reasons.append(f"feature count {X.shape[1]} != expected {EXPECTED_FEATURES}")
    if not set(train["cancelled"].unique()) <= {0, 1} or train["cancelled"].nunique() != 2:
        reasons.append(f"target 'cancelled' is not binary: values {sorted(train['cancelled'].unique())}")
    constant = [n for n, col in zip(names, X.T) if np.nanstd(col) < 1e-12]  # tolerance for float rounding
    if constant:
        reasons.append(f"constant feature(s): {constant}")
    share = float(train["cancelled"].mean())
    minority = min(share, 1 - share)
    if minority < min_minority:
        reasons.append(f"minority-class share {minority:.4f} below {min_minority}")
    return not reasons, reasons or [f"{X.shape[0]} rows x {X.shape[1]} features, no missing, binary target, "
                                    f"no constant feature, minority share {minority:.4f} >= {min_minority}"]


def model_gate(train, test, eta_pipe, cancel_pipe):
    reasons, ok = [], True
    baseline = float(np.sqrt(mean_squared_error(test["delivery_time_min"],
                                                np.full(len(test), train["delivery_time_min"].mean()))))
    rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], eta_pipe.predict(test))))
    gain = 1 - rmse / baseline
    if gain < ETA_IMPROVEMENT:
        ok = False
    reasons.append(f"ETA test RMSE {rmse:.3f} vs baseline {baseline:.3f}: {gain:.1%} better "
                   f"({'OK' if gain >= ETA_IMPROVEMENT else 'FAIL'}, need >= {ETA_IMPROVEMENT:.0%})")
    prob = cancel_pipe.predict_proba(test)[:, 1]
    if np.isnan(prob).any():
        ok = False
        reasons.append("cancel-risk probabilities contain NaN")
    pr_auc, pos = float(average_precision_score(test["cancelled"], prob)), float(test["cancelled"].mean())
    if pr_auc < PR_AUC_MULTIPLE * pos:
        ok = False
    reasons.append(f"cancel-risk PR-AUC {pr_auc:.4f} vs {PR_AUC_MULTIPLE} x positive rate {pos:.4f} = "
                   f"{PR_AUC_MULTIPLE * pos:.4f} ({'OK' if pr_auc >= PR_AUC_MULTIPLE * pos else 'FAIL'}); no NaN "
                   f"probabilities: {'OK' if not np.isnan(prob).any() else 'FAIL'}")
    return ok, reasons


def output_gate(test, eta_pipe, cancel_pipe, threshold):
    reasons = []
    labels = (cancel_pipe.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append(f"cancel-risk labels outside {{0, 1}}: {np.unique(labels)}")
    eta = eta_pipe.predict(test)
    if (eta <= 0).any():
        reasons.append(f"{int((eta <= 0).sum())} non-positive ETA predictions (min {eta.min():.2f})")
    return not reasons, reasons or [f"labels in {{0, 1}}; all {len(eta)} ETA predictions positive (min {eta.min():.2f})"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority", type=float, default=MIN_MINORITY_SHARE)
    args = ap.parse_args(argv)
    train, test = pd.read_csv(args.train), pd.read_csv(args.test)
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
    results = {"data-quality gate": data_quality_gate(train, cancel_pipe, args.min_minority),
               "model gate": model_gate(train, test, eta_pipe, cancel_pipe),
               "output gate": output_gate(test, eta_pipe, cancel_pipe, threshold)}
    for name, (ok, reasons) in results.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        for r in reasons:
            print(f"        - {r}")
    failed = [n for n, (ok, _) in results.items() if not ok]
    print("RELEASE BLOCKED: " + ", ".join(failed) if failed else "ALL GATES PASSED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
