"""Build the results dashboard's data file from the committed reports.

Run from the repository root (after the Part A to E scripts):
    python scripts/build_dashboard.py

Every number on the dashboard comes from a generated table between the
<!-- BEGIN AUTO:... --> markers of reports/*.md and docs/verification_log.md,
or from experiments/experiment_log.csv. Nothing is typed in by hand, so
re-running the pipeline and then this script keeps the dashboard in step.
Writes dashboard/data.js; open dashboard/index.html in a browser to view it.
"""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard" / "data.js"


def auto_block(path, name):
    """Return the text between the AUTO markers called `name` in `path`."""
    text = (ROOT / path).read_text(encoding="utf-8")
    m = re.search(rf"<!-- BEGIN AUTO:{re.escape(name)} -->(.*?)<!-- END AUTO:{re.escape(name)} -->",
                  text, re.S)
    assert m, f"AUTO:{name} not found in {path}"
    return m.group(1)


def tables(block):
    """Parse every Markdown table in `block` into a list of row dicts."""
    found, current = [], None
    for line in block.splitlines():
        line = line.strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line[1:-1].split("|")]
            if current is None:
                current = {"header": cells, "rows": []}
            elif not set("".join(cells)) <= set("-: "):
                extra = len(cells) - len(current["header"])
                if extra > 0:   # a '|' inside the first cell, e.g. "z-score (|z| > 3)"
                    cells = ["|".join(cells[:extra + 1])] + cells[extra + 1:]
                current["rows"].append(dict(zip(current["header"], cells)))
        elif current is not None:
            found.append(current["rows"])
            current = None
    if current is not None:
        found.append(current["rows"])
    return found


def num(text):
    """First number in a cell such as '7.55 ms' or '0.6667 (flagged: below 0.80)'."""
    m = re.search(r"-?\d[\d,]*\.?\d*(?:e-?\d+)?", str(text))
    return float(m.group(0).replace(",", "")) if m else None


def grab(pattern, text, cast=float):
    m = re.search(pattern, text, re.S)
    assert m, f"pattern not found: {pattern}"
    return cast(m.group(1).replace(",", ""))


def strip_md(text):
    return re.sub(r"[*`]", "", text)


A = "reports/partA_data_audit.md"
ETA = "reports/partB_eta_model.md"
CAN = "reports/partB_cancel_risk.md"
NN = "reports/partB_neural_challenger.md"
C = "reports/partC_customer_intelligence.md"
D = "reports/partD_support_assistant.md"
E = "reports/partE_serving_and_responsible_ai.md"
VLOG = "docs/verification_log.md"

data = {}

# ---------------- Part A: data audit ----------------
clean = tables(auto_block(A, "cleaning_log"))[0]
split = auto_block(A, "split_outliers")
merge = tables(auto_block(A, "merge_tables"))
eda = tables(auto_block(A, "eda"))
data["A"] = {
    "cleaning": [{"step": r["step"], "rows": int(r["rows"]), "missing": int(r["missing_cells"])} for r in clean],
    "train_rows": grab(r"Training rows: \*\*(\d+)\*\*", split, int),
    "test_rows": grab(r"test rows: \*\*(\d+)\*\*", split, int),
    "cancel_rate_train": grab(r"Cancellation rate: train ([\d.]+)", split),
    "outliers_train": grab(r"train (\d+)\*\*", split, int),
    "city_weather": [{"city": r["city"], "weather": r["weather"], "mean": num(r["mean_delivery_min"]),
                      "orders": int(r["orders"]), "cancel": num(r["cancel_rate"])} for r in merge[0]],
    "over60": [{"city": r["city"], "pct": num(r["pct_over_60_min"])} for r in merge[1]],
    "skew": [{"col": r["column"], "raw": num(r["skew_raw"]), "log": num(r["skew_log"])} for r in eda[0]],
    "corr": [{"feature": r["feature"], "r": num(r["pearson_r"])} for r in eda[1]],
    "quality": [{"dim": r["dimension"], "defect": r["defect found"], "rows": r["rows affected"]} for r in eda[2]],
}

# ---------------- Part B stage 1: ETA ----------------
base = auto_block(ETA, "baseline")
lk = tables(auto_block(ETA, "linear_knn"))
reg = tables(auto_block(ETA, "regularisation"))
trees = tables(auto_block(ETA, "trees"))
res = tables(auto_block(ETA, "residuals"))
with open(ROOT / "experiments" / "experiment_log.csv", newline="", encoding="utf-8") as f:
    log = list(csv.DictReader(f))
final = next(r for r in log if r["run_id"] == "FINAL")
data["ETA"] = {
    "baseline_rmse": grab(r"Baseline test RMSE[^*]*\*\*([\d.]+) min", base),
    "target_rmse": grab(r"at most \*\*([\d.]+) min", base),
    "final": {"model": final["model"], "test_rmse": float(final["test_rmse"]),
              "test_mae": float(final["test_mae"]), "test_r2": float(final["test_r2"])},
    "runs": [{"id": r["run_id"], "model": r["model"], "cv": float(r["cv_rmse_mean"]),
              "sd": float(r["cv_rmse_std"]), "val": float(r["val_rmse"])}
             for r in log if r["run_id"] != "FINAL"],
    "coefs": [{"feature": r["feature"], "coef": num(r["coef_min"])} for r in lk[0]],
    "knn": [{"k": int(r["k"]), "rmse": num(r["mean_cv_rmse"]), "sd": num(r["std_cv_rmse"])} for r in lk[1]],
    "alpha": [{"alpha": num(r["alpha"]), "lasso": num(r["lasso"]), "ridge": num(r["ridge"])} for r in reg[0]],
    "rf_importance": [{"feature": r["impurity_feature"], "impurity": num(r["impurity"]),
                       "perm_feature": r["permutation_feature"], "perm": num(r["perm_increase_rmse"])}
                      for r in trees[1]],
    "by_city": [{"name": r["city"], "n": int(r["orders"]), "rmse": num(r["rmse"])} for r in res[0]],
    "by_band": [{"name": r["band"], "n": int(r["orders"]), "rmse": num(r["rmse"])} for r in res[1]],
}

# ---------------- Part B stage 2: cancellation risk ----------------
fr = auto_block(CAN, "framing")
leak = auto_block(CAN, "leakage")
rs = tables(auto_block(CAN, "resampling"))[0]
tr = tables(auto_block(CAN, "tree"))[0]
thb = auto_block(CAN, "threshold")
th = tables(thb)
shap = tables(auto_block(CAN, "shap"))
cmp_nn = tables(auto_block(NN, "comparison"))[0]
epochs = tables(auto_block(NN, "epochs"))[0]


def cm(r):
    return {k: int(num(r[k])) for k in ("tn", "fp", "fn", "tp")}


data["CANCEL"] = {
    "pos_rate": grab(r"no-skill classifier = the test positive rate = \*\*([\d.]+)\*\*", fr),
    "dummy_acc": grab(r"dummy classifier on the test set: \*\*([\d.]+)\*\*", fr),
    "leak_auc": grab(r"ROC-AUC \*\*([\d.]+)\*\*", leak),
    "approaches": [{"name": r["approach"], "pr_auc": num(r["pr_auc"]), "sd": num(r["pr_auc_fold_std"]),
                    "roc_auc": num(r["roc_auc"]), "precision": num(r["precision"]), "recall": num(r["recall"])}
                   for r in rs],
    "tree": [{"tree": r["tree"], "train": num(r["train PR-AUC"]), "test": num(r["test PR-AUC"])} for r in tr],
    "threshold": grab(r"Selected threshold: ([\d.]+)", thb),
    "test_pr_auc": grab(r"Test PR-AUC of the refitted model: ([\d.]+)", thb),
    "test_roc_auc": grab(r"ROC-AUC ([\d.]+)\. For reference", thb),
    "cost_none": grab(r"flagging no order costs INR (\d+(?:\.\d+)?)", thb),
    "cost_all": grab(r"flagging every order costs INR (\d+(?:\.\d+)?)", thb),
    "test_at": [dict(cm(r), threshold=num(r["threshold"]), precision=num(r["precision"]),
                     recall=num(r["recall"]), cost=num(r["cost_per_1000"])) for r in th[0]],
    "sweep": [dict(cm(r), t=num(r["threshold"]), cost=num(r["cost_per_1000"]),
                   precision=num(r["precision"]), recall=num(r["recall"])) for r in th[1]],
    "shap": [{"feature": r["feature"], "value": num(r["mean_abs_shap"])} for r in shap[0]],
    "nn_compare": [{"model": r["model"], "threshold": num(r["threshold"]), "pr_auc": num(r["test PR-AUC"]),
                    "recall": num(r["recall"]), "precision": num(r["precision"]),
                    "cost": num(r["cost INR / 1,000 orders"])} for r in cmp_nn],
    "epochs": [{"epoch": int(r["epoch"]), "loss": num(r["train_loss"]), "val": num(r["val_pr_auc"])}
               for r in epochs],
}

# ---------------- Part C: customer intelligence ----------------
ktab = tables(auto_block(C, "k_table"))[0]
prof = tables(auto_block(C, "profiles"))[0]
pca = tables(auto_block(C, "pca"))
anom = tables(auto_block(C, "anomaly"))
recb = auto_block(C, "recommender")
rec = tables(recb)
ctext = (ROOT / C).read_text(encoding="utf-8")
names = {r["segment"]: r for r in tables(ctext.split("**Business names and actions")[1].split("<!--")[0])[0]}
centroids = {r["segment"]: r for r in pca[1]}
data["C"] = {
    "k": [{"k": int(r["K"]), "wcss": num(r["WCSS"]), "dunn": num(r["Dunn index"])} for r in ktab],
    "segments": [{"id": r["segment"], "name": strip_md(names[r["segment"]]["business name"]),
                  "action": names[r["segment"]]["recommended action"], "size": int(r["size"]),
                  "orders": num(r["monthly_orders"]), "aov": num(r["avg_order_value_inr"]),
                  "promo": num(r["promo_share"]), "late": num(r["late_night_share"]),
                  "pc1": num(centroids[r["segment"]]["PC1"]), "pc2": num(centroids[r["segment"]]["PC2"])}
                 for r in prof],
    "pca": [{"pc": r["component"], "ratio": num(r["explained variance ratio"])} for r in pca[0]],
    "anomaly": [{"method": r["method"], "flagged": int(r["flagged"]), "precision": num(r["precision"]),
                 "recall": num(r["recall"]), "f1": num(r["f1"])} for r in anom[0]],
    "contamination": [{"c": num(r["contamination"]), "precision": num(r["precision"]),
                       "recall": num(r["recall"]), "f1": num(r["f1"])} for r in anom[1]],
    "sparsity": grab(r"sparsity ([\d.]+)\*\*", recb),
    "ratings": grab(r"Ratings: (\d+)", recb, int),
    "rec_rmse": [{"name": r["predictor"], "rmse": num(r["test RMSE"])} for r in rec[0]],
}

# ---------------- Part D: support assistant ----------------
tri = tables(auto_block(D, "triage"))
ret = tables(auto_block(D, "retrieval"))
thd = tables(auto_block(D, "threshold"))
ig = tables(auto_block(D, "input_guard"))
judge = tables(auto_block(D, "judge"))
og = tables(auto_block(D, "output_guard"))[0]
jb = auto_block(D, "judge")
data["D"] = {
    "triage": [{"prompt": r["prompt"], "acc": num(r["accuracy"]), "invalid": num(r["invalid-output rate"])}
               for r in tri[0]],
    "triage_labels": [{"label": r["label"], "n": int(r["support"]), "recall": num(r["recall"])} for r in tri[1]],
    "retrievers": [{"name": r["retriever"], "hit3": num(r["Hit Rate@3"]), "mrr": num(r["MRR"])} for r in ret[1]],
    "ranks": [{"q": r["question"], "expected": r["expected"],
               "ranks": [r[k] for k in list(r)[3:]]} for r in ret[0]],
    "rank_cols": list(ret[0][0])[3:],
    "sweep": [{"t": num(r["threshold"]), "answered": num(r["golden answered"]),
               "refused": num(r["out-of-scope refused"]), "combined": num(r["combined correct-behaviour rate"])}
              for r in thd[2]],
    "oos": [{"q": r["question"], "type": r["type"], "sim": num(r["top dense similarity"])} for r in thd[1]],
    "guard": [{"check": r["check"], "precision": num(r["precision"]), "recall": num(r["recall"])} for r in ig[1]],
    "guard_cases": [{"msg": r["message"], "truth": r["truth"], "l1": r["level 1 (keywords)"],
                     "l2": r["level 2 (classifier)"], "combined": r["combined"]} for r in ig[0]],
    "output_guard": [{"input": r["input response"], "output": r["guarded output"]} for r in og],
    "judge": [{"dim": r["dimension"], "score": num(r["mean score"])} for r in judge[0]],
    "human_vs_judge": [{"q": int(r["question_no"]), "human": int(r["human_accuracy"]),
                        "judge": int(r["judge accuracy"])} for r in judge[3]],
    "judge_mad": grab(r"Mean absolute difference \*\*([\d.]+)\*\*", jb),
}

# ---------------- Part E: serving and responsible AI ----------------
lt = tables(auto_block(VLOG, "load_test"))
drift = tables(auto_block(E, "drift"))
fair = tables(auto_block(E, "fairness"))
ov = tables(auto_block(E, "oversight"))[0]
overall = {r["metric"]: r["value"] for r in lt[0]}
vtext = (ROOT / VLOG).read_text(encoding="utf-8")
gate_run = vtext.split("**Passing run", 1)[1].split("ALL GATES PASSED", 1)[0]
gates = []
for line in gate_run.splitlines():
    m = re.match(r"\[(PASS|FAIL)\] (.+)", line.strip())
    if m:
        gates.append({"status": m.group(1), "gate": m.group(2), "reasons": []})
    elif line.strip().startswith("- ") and gates:
        gates[-1]["reasons"].append(line.strip()[2:])
assert len(gates) == 3, gates
data["E"] = {
    "gates": gates,
    "latency": {k: num(overall[f"{k} latency"]) for k in ("P50", "P95", "P99")},
    "requests": int(num(overall["requests"])),
    "endpoints": [{"endpoint": r["endpoint"], "n": int(r["requests"]), "p50": num(r["p50"]),
                   "p95": num(r["p95"]), "p99": num(r["p99"])} for r in lt[1]],
    "drift": [{"feature": r["feature"], "ks": num(r["KS statistic"]), "psi_test": num(a["PSI"]),
               "psi": num(r["PSI"]), "flag": r["flag"]} for a, r in zip(drift[0], drift[1])],
    "fairness": [{"city": r["city"], "n": int(r["orders"]), "sel": num(r["selection rate"]),
                  "tpr": num(r["TPR (recall)"]), "fpr": num(r["FPR"])} for r in fair[0]],
    "fair_summary": [{"measure": r["measure"], "value": r["value"]} for r in fair[1]],
    "bands": [{"band": r["band"], "range": r["P(cancel) range"], "action": r["action"],
               "per1000": num(r["orders per 1,000"]), "rate": num(r["cancel rate in band"])} for r in ov],
}

OUT.parent.mkdir(exist_ok=True)
OUT.write_text("// Generated by scripts/build_dashboard.py from the reports. Do not edit by hand.\n"
               "window.DASHBOARD_DATA = " + json.dumps(data, indent=1) + ";\n", encoding="utf-8")
print(f"Wrote {OUT.relative_to(ROOT)} | ETA test RMSE {data['ETA']['final']['test_rmse']} | "
      f"cancel threshold {data['CANCEL']['threshold']} | {len(data['C']['segments'])} segments | "
      f"P95 {data['E']['latency']['P95']} ms")
