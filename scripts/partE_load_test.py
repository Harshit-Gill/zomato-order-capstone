"""Part E task 4: send 200 simulated requests through the test client and report latency.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_load_test.py
Writes logs/predictions.jsonl (gitignored) and the latency table + 20 sample log
lines into docs/verification_log.md.
"""
import json
import os

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app, monitor
from src.features import RAW_INPUT_COLUMNS
from src.report_utils import md_table, write_auto_section

LOG = "logs/predictions.jsonl"
if os.path.exists(LOG):
    os.remove(LOG)                      # start a clean log for this run
rng = np.random.default_rng(42)
test = pd.read_csv("data/test.csv").dropna(subset=RAW_INPUT_COLUMNS)
rows = test.sample(180, random_state=42)
questions = ["How long does a refund take after I cancel?", "Can I use two promo codes?",
             "My food is 40 minutes late, do I get anything?", "What is the capital of France?"]

with TestClient(app) as client:
    for k, (_, row) in enumerate(rows.iterrows()):
        body = {c: row[c] for c in RAW_INPUT_COLUMNS}
        body.update({"restaurant_id": int(row.restaurant_id), "items": int(row["items"]),
                     "rider_load": int(row.rider_load), "promo_used": int(row.promo_used)})
        path = "/predict/eta" if k % 2 == 0 else "/predict/cancel-risk"
        assert client.post(path, json=body).status_code == 200
    for k in range(20):
        assert client.post("/support/ask", json={"question": questions[k % 4]}).status_code == 200
    snap = monitor.snapshot()

lines = open(LOG, encoding="utf-8").read().splitlines()
assert len(lines) == 200, len(lines)
lat = pd.DataFrame([json.loads(l) for l in lines])
per_endpoint = (lat.groupby("endpoint")["latency_ms"]
                .agg(requests="count", p50=lambda s: np.percentile(s, 50), p95=lambda s: np.percentile(s, 95),
                     p99=lambda s: np.percentile(s, 99)).reset_index())
overall = snap["latency"]
print(f"200 requests: P50 {overall['p50_ms']:.2f} ms, P95 {overall['p95_ms']:.2f} ms, P99 {overall['p99_ms']:.2f} ms "
      f"| counter: {snap['total_predictions']} predictions, {snap['total_errors']} errors | gauge: "
      f"{snap['flagged_share_last_100']:.2f} of the last 100 cancel-risk predictions flagged")
sample = [lines[i] for i in sorted(set(np.linspace(0, 199, 20).astype(int)))]
write_auto_section("docs/verification_log.md", "load_test", "\n\n".join([
    "Command: `PYTHONPATH=. python scripts/partE_load_test.py` (90 ETA, 90 cancel-risk and 20 support requests "
    "through FastAPI's TestClient; latency is measured inside each endpoint).",
    "| metric | value |\n|---|---|\n"
    f"| requests | {overall['count']} |\n| P50 latency | {overall['p50_ms']:.2f} ms |\n"
    f"| P95 latency | {overall['p95_ms']:.2f} ms |\n| P99 latency | {overall['p99_ms']:.2f} ms |\n"
    f"| mean latency | {overall['mean_ms']:.2f} ms |\n| counter: total predictions / errors | "
    f"{snap['total_predictions']} / {snap['total_errors']} |\n| gauge: share of last 100 cancel-risk predictions "
    f"flagged | {snap['flagged_share_last_100']:.2f} |",
    "Per endpoint (ms):", md_table(per_endpoint, floatfmt="{:.2f}"),
    "**20 sample lines from `logs/predictions.jsonl`** (no request body, identifiers, personal data or keys):",
    "```\n" + "\n".join(sample) + "\n```",
]))
