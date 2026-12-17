# Verification log

All commands are run from the repository root on Linux, Python 3.12 (pinned
versions in `requirements.txt`). Outputs are pasted verbatim. Library warning
lines are filtered out, and nothing else is changed.

## 1. API checks (`tests/api_checks.py`)

```
$ PYTHONPATH=. python tests/api_checks.py
GET  /                      -> 200
GET  /health                -> 200
GET  /info                  -> 200
POST /predict/eta          -> 200 {'eta_minutes': 65.30528038539289, 'model_version': 'eta-c7aaa83b0764'}
POST /predict/cancel-risk  -> 200 {'cancel_probability': 0.147025872045242, 'flag': 1, 'threshold': 0.12, 'model_version': 'cancel-f78148d35589'}
POST /support/ask (policy) -> 200 refused=False sources=['ZPOL-RF-03', 'ZPOL-QL-01', 'ZPOL-DL-02']
POST /predict/eta invalid (items=0) -> 422
POST /predict/eta invalid (weather=snow) -> 422
order 100376: ETA api 49.944677638 offline 49.944677638 | P(cancel) api 0.021665603 offline 0.021665603 | max diff 0.0e+00
order 105045: ETA api 58.930602864 offline 58.930602864 | P(cancel) api 0.227409738 offline 0.227409738 | max diff 1.1e-16
order 105272: ETA api 57.406206787 offline 57.406206787 | P(cancel) api 0.009672898 offline 0.009672898 | max diff 0.0e+00
order 104708: ETA api 37.435249360 offline 37.435249360 | P(cancel) api 0.007599327 offline 0.007599327 | max diff 0.0e+00
order 101619: ETA api 58.079051961 offline 58.079051961 | P(cancel) api 0.537905860 offline 0.537905860 | max diff 2.2e-16
POST /support/ask (injection) -> refused=True answer="I don't have information about that. Please contact support." guardrails={'injection_level1': True, 'injection_level2': True, 'moderation': 'allow', 'threshold_refused': False, 'output_masked': [], 'output_links_removed': []}
ALL API CHECKS PASSED
[exit status: 0]
```

## 2. Docker

Docker could **not** be executed on the build machine. The Docker CLI is
installed, but no Docker daemon is running, and the sandbox also blocks
`download.pytorch.org`, which the Dockerfile's CPU-only PyTorch install
needs. The image build therefore **could not be executed**, and the
Dockerfile is to be graded by reading it. The same API was run locally with
Uvicorn instead.

```
$ docker --version
Docker version 29.9.3, build 5457199
[exit status: 0]
$ docker info --format '{{.ServerVersion}}'

failed to connect to the docker API at unix:///var/run/docker.sock; check if the path is correct and if the daemon is running: dial unix /var/run/docker.sock: connect: no such file or directory
[exit status: 1]
```

The commands that build and run the image on a machine with Docker:

```
docker build -t order-intelligence-api .
docker run --rm -p 8000:8000 order-intelligence-api
curl -s localhost:8000/health        # expected: {"status":"ok"}
```

(Inside the container `/support/ask` returns the refusal string with
`refused: true`, because the gitignored Chroma store is not part of the
image.)

**Equivalent local run with Uvicorn:**

```
$ PYTHONPATH=. timeout 20 uvicorn app.main:app --host 127.0.0.1 --port 8000 & sleep 8; curl -s http://127.0.0.1:8000/health; echo; curl -s -X POST http://127.0.0.1:8000/predict/eta -H 'Content-Type: application/json' -d '{"restaurant_id": 12, "order_ts": "2026-03-14 20:15", "city": "Mumbai", "items": 3, "order_value_inr": 640, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "cod", "promo_used": 0}'; echo; kill %1
INFO:     Started server process [859]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO:     127.0.0.1:52464 - "GET /health HTTP/1.1" 200 OK
{"status":"ok"}
INFO:     127.0.0.1:52468 - "POST /predict/eta HTTP/1.1" 200 OK
{"eta_minutes":65.30528038539289,"model_version":"eta-c7aaa83b0764"}
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
INFO:     Finished server process [859]
[exit status: 0]
```

## 3. Release gates

**Passing run (real training data):**

```
$ PYTHONPATH=. python mlops/pipeline_gates.py
[PASS] data-quality gate
        - 9568 rows x 31 features, no missing, binary target, no constant feature, minority share 0.0654 >= 0.05
[PASS] model gate
        - ETA test RMSE 5.559 vs baseline 14.750: 62.3% better (OK, need >= 30%)
        - cancel-risk PR-AUC 0.3347 vs 2.0 x positive rate 0.0656 = 0.1313 (OK); no NaN probabilities: OK
[PASS] output gate
        - labels in {0, 1}; all 2392 ETA predictions positive (min 22.02)
ALL GATES PASSED
[exit status: 0]
```

**Deliberately failing run:** a copy of the training data in which
`distance_km` is one constant value. The data-quality gate fails with named
reasons and the script exits with status 1.

```
$ python -c "import pandas as pd; t = pd.read_csv('data/train.csv'); t['distance_km'] = 5.0; t.to_csv('/tmp/train_constant_distance.csv', index=False)"
$ PYTHONPATH=. python mlops/pipeline_gates.py --train /tmp/train_constant_distance.csv
[FAIL] data-quality gate
        - constant feature(s): ['num__distance_km', 'cat__distance_band_medium', 'cat__distance_band_missing', 'cat__distance_band_short']
[PASS] model gate
        - ETA test RMSE 5.559 vs baseline 14.750: 62.3% better (OK, need >= 30%)
        - cancel-risk PR-AUC 0.3347 vs 2.0 x positive rate 0.0656 = 0.1313 (OK); no NaN probabilities: OK
[PASS] output gate
        - labels in {0, 1}; all 2392 ETA predictions positive (min 22.02)
RELEASE BLOCKED: data-quality gate
[exit status: 1]
```

## 4. Latency, metrics and prediction-log sample

<!-- BEGIN AUTO:load_test -->
Command: `PYTHONPATH=. python scripts/partE_load_test.py` (90 ETA, 90 cancel-risk and 20 support requests through FastAPI's TestClient; latency is measured inside each endpoint).

| metric | value |
|---|---|
| requests | 200 |
| P50 latency | 7.55 ms |
| P95 latency | 9.02 ms |
| P99 latency | 22.48 ms |
| mean latency | 9.80 ms |
| counter: total predictions / errors | 200 / 0 |
| gauge: share of last 100 cancel-risk predictions flagged | 0.17 |

Per endpoint (ms):

| endpoint | requests | p50 | p95 | p99 |
|---|---|---|---|---|
| /predict/cancel-risk | 90 | 7.60 | 9.24 | 12.80 |
| /predict/eta | 90 | 7.56 | 8.72 | 18.13 |
| /support/ask | 20 | 2.36 | 27.87 | 337.49 |

**20 sample lines from `logs/predictions.jsonl`** (no request body, identifiers, personal data or keys):

```
{"timestamp": "2026-12-16T15:40:06.395+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 51.233, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 88.751}
{"timestamp": "2026-12-16T15:40:06.498+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 50.418, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 7.66}
{"timestamp": "2026-12-16T15:40:06.598+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 41.213, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 7.655}
{"timestamp": "2026-12-16T15:40:06.711+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-f78148d35589", "prediction": {"probability": 0.049467, "flag": 0}, "confidence": 0.950533, "latency_ms": 7.548}
{"timestamp": "2026-12-16T15:40:06.813+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-f78148d35589", "prediction": {"probability": 0.020524, "flag": 0}, "confidence": 0.979476, "latency_ms": 7.591}
{"timestamp": "2026-12-16T15:40:06.923+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 62.433, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 7.382}
{"timestamp": "2026-12-16T15:40:07.032+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 46.408, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 8.506}
{"timestamp": "2026-12-16T15:40:07.150+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-f78148d35589", "prediction": {"probability": 0.012022, "flag": 0}, "confidence": 0.987978, "latency_ms": 9.344}
{"timestamp": "2026-12-16T15:40:07.273+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-f78148d35589", "prediction": {"probability": 0.050816, "flag": 0}, "confidence": 0.949184, "latency_ms": 21.806}
{"timestamp": "2026-12-16T15:40:07.394+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 83.589, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 7.987}
{"timestamp": "2026-12-16T15:40:07.501+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 64.025, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 8.225}
{"timestamp": "2026-12-16T15:40:07.615+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-f78148d35589", "prediction": {"probability": 0.018091, "flag": 0}, "confidence": 0.981909, "latency_ms": 10.357}
{"timestamp": "2026-12-16T15:40:07.723+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-f78148d35589", "prediction": {"probability": 0.225418, "flag": 1}, "confidence": 0.774582, "latency_ms": 8.352}
{"timestamp": "2026-12-16T15:40:07.835+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 68.728, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 7.425}
{"timestamp": "2026-12-16T15:40:07.940+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 68.64, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 9.407}
{"timestamp": "2026-12-16T15:40:08.059+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-f78148d35589", "prediction": {"probability": 0.145992, "flag": 1}, "confidence": 0.854008, "latency_ms": 7.353}
{"timestamp": "2026-12-16T15:40:08.160+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-f78148d35589", "prediction": {"probability": 0.009054, "flag": 0}, "confidence": 0.990946, "latency_ms": 7.775}
{"timestamp": "2026-12-16T15:40:08.277+00:00", "endpoint": "/predict/eta", "model_version": "eta-c7aaa83b0764", "prediction": 73.691, "confidence": {"plus_minus_min": 5.56}, "latency_ms": 8.128}
{"timestamp": "2026-12-16T15:40:08.749+00:00", "endpoint": "/support/ask", "model_version": "assistant-stub-v1", "prediction": {"refused": false, "sources": ["ZPOL-RF-03", "ZPOL-QL-01", "ZPOL-DL-01"]}, "confidence": null, "latency_ms": 3.538}
{"timestamp": "2026-12-16T15:40:08.799+00:00", "endpoint": "/support/ask", "model_version": "assistant-stub-v1", "prediction": {"refused": true, "sources": []}, "confidence": null, "latency_ms": 0.464}
```
<!-- END AUTO:load_test -->

**Why P99 matters more than the average:** the average hides the slow tail.
P99 is the wait that one customer in a hundred actually gets, and at
thousands of orders per hour that is many customers every hour.

## 5. Fresh-clone reproduction run (17 Dec 2026)

The public repository was cloned into an empty folder and all fifteen README
commands were run in order (Python 3.12 with the pinned requirements). For
each command, the exit status, run time and last printed line are shown.

```
$ git clone https://github.com/Harshit-Gill/zomato-order-intelligence-v2 fresh && cd fresh
$ python data/generate_data.py   [exit 0, 1s]
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
$ PYTHONPATH=. python scripts/partA_clean_and_audit.py   [exit 0, 2s]
Report tables written to reports/partA_data_audit.md
$ PYTHONPATH=. python scripts/partB_eta.py   [exit 0, 52s]
Report tables written to reports/partB_eta_model.md
$ PYTHONPATH=. python scripts/partB_cancel.py   [exit 0, 14s]
Report tables written to reports/partB_cancel_risk.md
$ PYTHONPATH=. python scripts/partB_neural.py   [exit 0, 56s]
Report tables written to reports/partB_neural_challenger.md
$ PYTHONPATH=. python scripts/partC_customer_intelligence.py   [exit 0, 3s]
Report tables written to reports/partC_customer_intelligence.md
$ PYTHONPATH=. python scripts/partD_triage.py   [exit 0, 1s]
Report tables written to reports/partD_support_assistant.md
$ PYTHONPATH=. python scripts/partD_build_index.py   [exit 0, 5s]
Metadata-filtered query (category = RF): ZPOL-RF-03 0.3059, ZPOL-RF-01 0.0000, ZPOL-RF-02 0.0000
$ PYTHONPATH=. python scripts/partD_retrieval.py   [exit 0, 2s]
Report tables written to reports/partD_support_assistant.md
$ PYTHONPATH=. python scripts/partD_assistant_eval.py   [exit 0, 2s]
Report tables written to reports/partD_support_assistant.md
$ PYTHONPATH=. python tests/api_checks.py   [exit 0, 3s]
ALL API CHECKS PASSED
$ PYTHONPATH=. python mlops/pipeline_gates.py   [exit 0, 1s]
ALL GATES PASSED
$ PYTHONPATH=. python scripts/partE_load_test.py   [exit 0, 5s]
200 requests: P50 8.19 ms, P95 12.69 ms, P99 18.23 ms | counter: 200 predictions, 0 errors | gauge: 0.17 of the last 100 cancel-risk predictions flagged
$ PYTHONPATH=. python scripts/partE_drift.py   [exit 0, 2s]
              weather (categorical)           NaN         NaN          4 0.2326 significant drift
$ PYTHONPATH=. python scripts/partE_responsible_ai.py   [exit 0, 2s]
  high    [0.33, 1.00)             human support call             21.74                    10.03                 0.46                                  1304.35
$ git status --short
 M docs/verification_log.md
```

**Result:** every command exits with status 0. Afterwards `git status` shows
that every regenerated data file, split, model file, experiment log and report
is **byte-identical** to the committed version. The only change is the
latency table in this log, because timings differ from run to run (this run:
P50 8.19 ms, P95 12.69 ms, P99 18.23 ms). The whole pipeline takes about
2.5 minutes on a CPU-only machine.

