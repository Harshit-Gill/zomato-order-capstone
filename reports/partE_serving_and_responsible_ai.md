# Part E: Serving, MLOps, monitoring and responsible AI

> **Note to author (delete before submission):** tables between the
> `BEGIN AUTO` / `END AUTO` markers are written by `scripts/partE_*.py`.
> The prose outside them is a draft: rewrite it in your own words.

Reproduce with:

```
PYTHONPATH=. python tests/api_checks.py
PYTHONPATH=. python mlops/pipeline_gates.py
PYTHONPATH=. python scripts/partE_load_test.py
PYTHONPATH=. python scripts/partE_drift.py
PYTHONPATH=. python scripts/partE_responsible_ai.py
```

Command outputs (API checks, Docker, gates, latency, log lines) are pasted in
`docs/verification_log.md`.

## 1. API

`app/main.py` (FastAPI) exposes `GET /`, `GET /health` (`{"status": "ok"}`),
`GET /info` (model names, versions, request fields, model features, excluded
columns and live monitoring metrics), `POST /predict/eta` (`eta_minutes`,
`model_version`), `POST /predict/cancel-risk` (`cancel_probability`, `flag`,
`threshold`, `model_version`) and `POST /support/ask` (`answer`, `refused`,
`sources`, `guardrails`). Requests are validated by Pydantic: for example
`items >= 1`, `weather` in {clear, rain, heavy_rain}, `city` one of the five
cities, `promo_used` 0 or 1, and `order_ts` in `YYYY-MM-DD HH:MM` form.
An invalid body returns 422.

**No training-serving skew:** the models are loaded once at start-up (FastAPI
lifespan). Each saved pipeline's first step is
`FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so the
API runs the same `build_features` code with the training-set restaurant
counts stored inside the pickle. Nothing is recomputed from request data.
`tests/api_checks.py` confirms API and offline predictions are equal within
1e-9 for five complete test orders. The serving feature list follows the
Part B leakage register (no `prep_time_min`, `refund_issued` or
`delivery_time_min`).

`/support/ask` runs the Part D pipeline: input guard (keywords + classifier),
harmful-content policy, retrieval with the similarity-threshold guard, answer,
and output guard. Inside the Docker image the Chroma store is absent (it is
gitignored and rebuilt by `scripts/partD_build_index.py`), so the endpoint
returns the refusal string with `refused: true` there.

## 2. Packaging

`requirements.txt` pins exact versions. `.gitignore` excludes `__pycache__/`,
virtual environments, `chroma_store/` and `logs/`. `.dockerignore` keeps the
same out of the build context. The `Dockerfile` starts from
`python:3.12-slim`, sets `WORKDIR /app`, copies and installs
`requirements.txt` before the code (so the dependency layer is cached),
installs PyTorch from the CPU-only index (`--extra-index-url
https://download.pytorch.org/whl/cpu`), and starts Uvicorn on port 8000 with
host 0.0.0.0. Docker could not be run on the build machine, so the image build
is documented as not executed in the verification log, and the API was run
with Uvicorn and the test client instead.

## 3. Release gates

`mlops/pipeline_gates.py` has three gates, each returning pass/fail with
reasons, and the script exits with status 1 if any gate fails:
- **data-quality gate** on `data/train.csv`: no missing values after the
  pipeline's imputation, exactly 31 features, binary `cancelled`, no constant
  feature, and minority-class share of at least 5 percent;
- **model gate:** ETA test RMSE at least 30 percent below the mean baseline,
  cancel-risk PR-AUC at least twice the positive rate, and no NaN probabilities;
- **output gate:** cancel-risk labels only 0 or 1, and all ETA predictions positive.

The passing run and a deliberately failing run (a training copy with
`distance_km` set to a constant) are in the verification log.
**Why the 5 percent minority threshold is configurable (draft):**
cancellation is a naturally rare event (about 6.5 percent), so a fixed
"balanced classes" rule would block every release. The threshold is exposed as
`--min-minority` so it can be relaxed for rare targets without editing code,
while still catching a broken label column.

## 4. Structured logging and metrics

Every prediction request appends one JSON line to `logs/predictions.jsonl`
(gitignored) with `timestamp`, `endpoint`, `model_version`, `prediction`,
`confidence` (cancel: max(p, 1 - p); ETA: the typical error of plus or minus
5.56 minutes; support: none) and `latency_ms`. It never logs the request
body, identifiers, personal data or keys. `mlops/monitoring.py` keeps a
counter (total predictions and errors), a gauge (share of the last 100
cancel-risk predictions flagged) and a latency distribution. The P50, P95 and
P99 from 200 simulated requests, and 20 sample log lines, are in the
verification log.
**Why P99 matters more than the average (draft):** the average hides the slow
tail. P99 is the delay that 1 in every 100 customers actually experiences, and
at thousands of orders per hour that is dozens of customers every hour, so it
is the number that breaks the sub-second decision budget.

## 5. Drift detection

`mlops/drift.py` computes, for six numeric inputs, the two-sample KS test and
the PSI (10 bins on reference quantiles, duplicate edges dropped, 1e-4 for
empty bins). For weather it computes PSI over four categories, with missing as
its own category. `prep_time_min` is monitored as a data input although the
leakage register excludes it from the model.

<!-- BEGIN AUTO:drift -->
Reference: `data/train.csv` (9568 rows; 193 with missing weather). Shifted copy of the test set: `distance_km` + 4, and 414 randomly chosen non-heavy-rain rows (missing weather included; seed 42) relabelled `heavy_rain`, so heavy_rain goes from 184 to 598 of 2392 rows (25%).

**(a) train vs test**

| feature | KS statistic | KS p-value | bins used | PSI | flag |
|---|---|---|---|---|---|
| items | 0.0080 | 0.9996 | 6 | 0.0007 | no drift |
| order_value_inr | 0.0133 | 0.8861 | 10 | 0.0017 | no drift |
| distance_km | 0.0142 | 0.8471 | 10 | 0.0031 | no drift |
| prep_time_min (not a model feature) | 0.0144 | 0.8324 | 10 | 0.0030 | no drift |
| rider_load | 0.0048 | 1.0000 | 5 | 0.0009 | no drift |
| promo_used | 0.0080 | 0.9996 | 1 | 0.0000 | no drift |
| weather (categorical) | nan | nan | 4 | 0.0007 | no drift |

**(b) train vs shifted test**

| feature | KS statistic | KS p-value | bins used | PSI | flag |
|---|---|---|---|---|---|
| items | 0.0080 | 0.9996 | 6 | 0.0007 | no drift |
| order_value_inr | 0.0133 | 0.8861 | 10 | 0.0017 | no drift |
| distance_km | 0.6178 | 0.0000 | 10 | 4.8945 | significant drift |
| prep_time_min (not a model feature) | 0.0144 | 0.8324 | 10 | 0.0030 | no drift |
| rider_load | 0.0048 | 1.0000 | 5 | 0.0009 | no drift |
| promo_used | 0.0080 | 0.9996 | 1 | 0.0000 | no drift |
| weather (categorical) | nan | nan | 4 | 0.2326 | significant drift |
<!-- END AUTO:drift -->

**Reading (draft):** train and test show no drift on any input. In the
shifted copy, `distance_km` drifts massively (PSI far above 0.2, and the KS test
rejects equality), and the weather mix also crosses 0.2. Every other input
stays stable.
**Retraining rule (draft):** if any model feature shows PSI above 0.2 on a
week of live traffic, or two features stay in the 0.1 to 0.2 "monitor" band
for two consecutive weeks, we retrain on the most recent data and re-run the
release gates before deploying. If the drift affects the ETA target itself
(late-delivery share or residual RMSE up by more than 20 percent), we retrain
immediately, regardless of PSI.

## 6. Responsible AI

### (i) Fairness of the cancel-risk flag across cities

<!-- BEGIN AUTO:fairness -->
Cancel-risk model on the test set at the chosen threshold **0.12**.

| city | orders | cancellations | selection rate | TPR (recall) | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1467 | 0.4848 | 0.1237 | 0.2105 |
| Delhi | 450 | 25 | 0.1244 | 0.4800 | 0.1035 | 0.2143 |
| Hyderabad | 426 | 29 | 0.1362 | 0.6207 | 0.1008 | 0.3103 |
| Mumbai | 525 | 29 | 0.1867 | 0.6207 | 0.1613 | 0.1837 |
| Pune | 473 | 41 | 0.1247 | 0.5122 | 0.0880 | 0.3559 |

| measure | value |
|---|---|
| demographic parity difference (max - min selection rate) | 0.0622 |
| equal-opportunity difference (max - min TPR) | 0.1407 |
| selection ratio (min / max selection rate) | 0.6667 (flagged: below 0.80) |
<!-- END AUTO:fairness -->

**Interpretation (draft):** Mumbai orders are flagged noticeably more often
than Delhi or Pune orders, so the selection ratio falls below 0.80 and is
flagged. Part of this is real: Mumbai's false-positive rate is also the highest,
so more of its completed orders get a confirmation message. The numbers rest on
only 25 to 41 cancellations per city, so the TPR differences of about 0.14
could easily be noise (one or two orders move a city's recall by 3 to 4
points). City is used directly as a model feature, and other features such as
COD share and distance may differ by city.
**Mitigation and trade-off:** remove `city` from the cancel-risk features (or
use per-city thresholds chosen to equalise false-positive rates). That would
reduce the gap in confirmation messages, at the cost of a slightly higher
total cost if city carries real signal. Any change should be re-checked on a
larger sample before it is adopted.

### (ii) Privacy

| file | column / key | class | note |
|---|---|---|---|
| orders.csv | order_id | direct identifier | identifies one transaction, linkable to a person |
| orders.csv | customer_id | direct identifier | identifies a customer |
| orders.csv | restaurant_id | quasi-identifier | business id; with time and city it narrows down an order |
| orders.csv | order_ts | quasi-identifier | exact time, highly identifying with location |
| orders.csv | city | quasi-identifier | location |
| orders.csv | items, order_value_inr | quasi-identifier | unusual baskets can single out a person |
| orders.csv | distance_km | quasi-identifier | with restaurant, approximates the home location |
| orders.csv | prep_time_min, rider_load, weather | non-identifying | operational conditions |
| orders.csv | payment_mode, promo_used | quasi-identifier | behavioural attributes |
| orders.csv | delivery_time_min, cancelled, refund_issued | non-identifying | outcomes (sensitive in combination only) |
| restaurants.csv | restaurant_id, cuisine, rating, avg_prep_min, price_tier | non-identifying | business data, not personal |
| customers.csv | customer_id | direct identifier | identifies a customer |
| customers.csv | city | quasi-identifier | location |
| customers.csv | monthly_orders, avg_order_value_inr, promo_share, late_night_share | quasi-identifier | behavioural profile; a rare combination can single someone out |
| anomaly_truth.csv | order_id | direct identifier | points to individual orders |
| interactions.csv | user_id | direct identifier | identifies a panel user |
| interactions.csv | restaurant_id | quasi-identifier | taste history can re-identify |
| interactions.csv | rating | quasi-identifier | part of a re-identifiable rating history |
| tickets.csv | ticket_id | direct identifier | links to the customer who wrote it |
| tickets.csv | text | quasi-identifier | free text can contain names, numbers and addresses |
| tickets.csv | category | non-identifying | label |
| help_center.json | doc_id, text | non-identifying | public policy text |
| golden_set.json | question, expected_doc_id | non-identifying | synthetic evaluation questions |

**Definitions:** *pseudonymisation* replaces identifiers with a reversible or
consistent token (for example a keyed hash), so the data can still be linked
back by whoever holds the key. *Anonymisation* removes or generalises the data
so that no one, by any reasonable means, can re-identify the person, and it
cannot be reversed.
**Decision (draft):** prediction logs store **no identifiers at all**:
no order_id, customer_id, request body or free text, only the timestamp,
endpoint, model version, prediction, confidence and latency. Monitoring,
latency and drift dashboards do not need to know *who* ordered. If an incident
ever requires tracing a prediction, the API could add a pseudonymous request
id (a keyed hash held by the platform team). That id would be pseudonymised,
not anonymised, so it would be governed as personal data.

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` and
`docs/decisions.md` (decision records and a risk register).

### (iv) Human oversight

<!-- BEGIN AUTO:oversight -->
Band edges come from the Stage 2 cost sweep on training out-of-fold probabilities: **0.12** is the cost-optimal threshold when a flag triggers an INR 15 confirmation message (the saved threshold), and **0.33** is the cost-optimal threshold of the same sweep when the flag triggers a human call, assumed to cost INR 60. A missed cancellation costs INR 120. Volumes are per 1,000 orders (training out-of-fold predictions, no test data).

| band | P(cancel) range | action | orders per 1,000 | cancellations per 1,000 | cancel rate in band | cost implication (INR per 1,000 orders) |
|---|---|---|---|---|---|---|
| low | [0.00, 0.12) | no action | 855.14 | 33.44 | 0.04 | 4013.38 |
| medium | [0.12, 0.33) | proactive confirmation message | 123.12 | 21.95 | 0.18 | 1846.78 |
| high | [0.33, 1.00) | human support call | 21.74 | 10.03 | 0.46 | 1304.35 |
<!-- END AUTO:oversight -->

**Reading (draft):** about 86 percent of orders need no action. About 12
percent get an automated confirmation message, and about 2 percent (the
highest-risk orders, where almost half actually cancel) go to a human agent.
Human effort is therefore concentrated where it changes outcomes, and the
agent can override the model, for example by not calling a regular customer
whose COD order the model distrusts.
