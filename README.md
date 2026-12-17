# Zomato Order Intelligence Platform (capstone)

One reproducible repository for a fictional food-delivery Order Intelligence
team: a cleaned and audited order dataset, a delivery-time (ETA) model, a
cancellation-risk classifier with a neural challenger, customer segmentation,
anomaly detection and a recommender, an LLM support assistant, and a served,
monitored API. All data is synthetic and produced by `data/generate_data.py`;
no real Zomato data, policy or system is involved.

## Environment

- Python 3.12 on Linux (CPU only). Exact versions are pinned in `requirements.txt`.
- Install: `python -m venv .venv && source .venv/bin/activate && pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt` (the extra index gives the CPU-only PyTorch build).
- Stack used for every number in the reports: NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, XGBoost 3.4.1, PyTorch 2.15.0, ChromaDB 1.5.9 (Linux x86-64).

## Reproduce everything (run from the repository root)

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `Cleaned row count: 11960  (all cleaning assertions passed)` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `Chosen model: R06 lasso_gridsearch_best \| FINAL test RMSE 5.559, MAE 4.149, R2 0.8579 \| reduction vs baseline 62.3% (target 30%) -> MET` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `Saved models/cancel_pipeline.joblib (3.5 KB, first step build_features) and models/cancel_threshold.json (threshold 0.12)` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `Stage 3 neural network       thr 0.59 \| PR-AUC 0.2871 \| recall 0.592 \| precision 0.190 \| cost INR 5694.0/1000` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `Ratings 19694, sparsity 0.9179 \| test RMSE: global mean 1.1751, item-based 1.0055` |
| 7 | `PYTHONPATH=. python scripts/partD_triage.py` | `few-shot   accuracy 0.93 \| invalid outputs 0.07` |
| 8 | `PYTHONPATH=. python scripts/partD_build_index.py` | `Chroma collection 'help_center' (metadata {'hnsw:space': 'cosine'}) holds 18 documents` |
| 9 | `PYTHONPATH=. python scripts/partD_retrieval.py` | table of ranks, then Hit Rate@3 and MRR per retriever (hybrid best: 0.75, 0.6771) |
| 10 | `PYTHONPATH=. python scripts/partD_assistant_eval.py` | `Threshold sweep -> chosen 0.25 (combined rate 0.8333) \| LLM back-end: stub` |
| 11 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` |
| 12 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `ALL GATES PASSED` (exit status 0) |
| 13 | `PYTHONPATH=. python scripts/partE_load_test.py` | `200 requests: P50 8.19 ms, P95 12.69 ms, P99 18.23 ms \| counter: 200 predictions, 0 errors \| gauge: 0.17 of the last 100 cancel-risk predictions flagged` (timings vary by machine) |
| 14 | `PYTHONPATH=. python scripts/partE_drift.py` | `Missing weather: train 193 of 9568, test 46 of 2392 \| heavy_rain in test 184 -> 598 after relabelling 414 rows` |
| 15 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | `Demographic parity difference 0.0622 \| equal-opportunity difference 0.1407 \| selection ratio 0.6667 (FLAGGED (< 0.80))` |

A full run from a fresh clone takes about 2.5 minutes on a CPU and reproduces every committed file byte for byte (see `docs/verification_log.md`, section 5). Steps 3 to 15 depend on the files written by the earlier steps, so run them in this order. Step 8 must run before 9, 10, 11 and 13 (it builds the gitignored Chroma store).

## Results dashboard

This is an optional extra on top of the required deliverables. `dashboard/index.html` is a small app that opens in any browser with no server and no extra packages. It has a sidebar with these pages:

- **Overview**: headline numbers from every Part, a live sample order and the main decisions.
- **Delivery time** and **Cancellation risk**: edit an order and the saved models (`models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`) score it instantly, with the terms that moved the result, "what if" scenarios, and the Part B evaluation charts.
- **AI support**: a chat with the Part D assistant. Every message goes through the same steps as `app/assistant.py`: injection checks, moderation, the hybrid policy search with the 0.25 refusal threshold, then the answer and the output filter. A side panel shows what each step did. Part D's evaluation charts sit below the chat.
- **Customer insights**, **Data audit** and **System health**: Parts C, A and E, including the three release gates.

By default the chat answers the way the project's stub model does, by quoting the top policy. The "Turn on AI" button downloads Qwen 2.5 0.5B Instruct (about 500 MB, once) and runs it in the browser, on the GPU when one is available and otherwise on the CPU. It then writes the replies from the retrieved policies with `prompts/rag_answer.txt`, and the exact policy is still shown under each answer. This needs an internet connection and a recent Chrome or Edge.

How it is built:

- `python scripts/build_dashboard.py` writes `dashboard/data.js` from the generated tables in `reports/`, `docs/verification_log.md` and `experiments/experiment_log.csv`.
- `PYTHONPATH=. python scripts/export_browser_models.py` writes `dashboard/models.js` (the two linear pipelines' coefficients, scalers and encoders, the restaurant profiles and the policy search index) and `dashboard/check_cases.json` (Python's own predictions and rankings for test cases).
- `dashboard/engine.js` repeats the feature building, the preprocessing, both models, the retrievers and the guardrails in JavaScript.
- `node scripts/check_browser_models.mjs` compares the browser version with Python: ETA within 1e-13 minutes, cancellation probability within 1e-15, the same policy rankings for 24 questions, and the same guardrail results as the Part D tables.

Re-run the two Python scripts after the pipeline above and the dashboard shows the new results.

## Running the API (for a new engineer)

```
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
PYTHONPATH=. python scripts/partD_build_index.py      # builds chroma_store/ for /support/ask
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then open `/docs` on port 8000 for the interactive API page, or call `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` (same JSON body: `restaurant_id, order_ts "YYYY-MM-DD HH:MM", city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used`) and `POST /support/ask` (`{"question": "..."}`). Every request writes one line to `logs/predictions.jsonl`.

With Docker: `docker build -t order-intelligence-api .` then `docker run --rm -p 8000:8000 order-intelligence-api`. Docker could not be run on the build machine (see `docs/verification_log.md`), so the Dockerfile was not executed there; the API was verified with Uvicorn and FastAPI's TestClient.

## Free-path choices

The project was built on a machine where huggingface.co could not be reached, so the brief's documented fallbacks are used:

- **Language model:** a deterministic stub with the same function signature as the local Qwen 2.5 0.5B Instruct path (`app/llm.py`): keyword rules for triage, the top retrieved policy text for answers, a word-overlap scorer for the judge. On a machine that can download the model, `USE_LOCAL_LLM=1` switches to Qwen through transformers (greedy decoding).
- **Embeddings:** TF-IDF vectors (English stop-words removed) with cosine similarity stand in for all-MiniLM-L6-v2 and are labelled "dense (TF-IDF stand-in)" in every table (`USE_SENTENCE_TRANSFORMERS=1` uses MiniLM if it can be loaded).
- **Cross-encoder:** none could be downloaded, so re-ranked row (d) is reported as identical to hybrid row (c) (`USE_CROSS_ENCODER=1` tries `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Vector store:** ChromaDB in-process at `chroma_store/` (gitignored; rebuild with `scripts/partD_build_index.py`).
- **Docker:** not available on the build machine; Dockerfile written and committed, API run with Uvicorn instead.

## Repository layout

| Path | Contents |
|---|---|
| `data/` | `generate_data.py` and every file it writes; `train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv` (Part A); `oos_questions.json` and `human_grades.json` (Part D) |
| `src/` | importable modules: `cleaning.py` (Part A), `features.py` (`build_features`, preprocessing), `customer_intel.py` (Part C), `report_utils.py` |
| `scripts/` | `partA_clean_and_audit.py`, `partB_eta.py`, `partB_cancel.py`, `partB_neural.py`, `partC_customer_intelligence.py`, `partD_triage.py`, `partD_build_index.py`, `partD_retrieval.py`, `partD_assistant_eval.py`, `partE_load_test.py`, `partE_drift.py`, `partE_responsible_ai.py`, `build_dashboard.py`, `export_browser_models.py`, `check_browser_models.mjs` |
| `dashboard/` | `index.html`, `style.css`, `app.js`, `engine.js` (the dashboard app) and the generated `data.js`, `models.js`, `check_cases.json` |
| `reports/` | one Markdown report per Part / stage |
| `experiments/` | `experiment_log.csv` (Part B Stage 1) |
| `models/` | `eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt` |
| `prompts/` | `triage_zero_shot.txt`, `triage_few_shot.txt`, `rag_answer.txt`, `judge_rubric.txt` |
| `app/` | `main.py` (FastAPI), `llm.py`, `triage.py`, `retrieval.py`, `assistant.py` |
| `guardrails/` | `input_guard.py`, `output_guard.py` |
| `mlops/` | `pipeline_gates.py`, `monitoring.py`, `drift.py` |
| `tests/` | `api_checks.py` |
| `docs/` | `verification_log.md`, `model_card_eta.md`, `model_card_cancel_risk.md`, `decisions.md` |
| `logs/`, `chroma_store/` | created at run time, gitignored |

Each report mixes generated tables (between `<!-- BEGIN AUTO:... -->` markers, rewritten whenever the script runs) with written analysis outside the markers.

## Data dictionary

### `orders.csv` (raw, deliberately dirty; 12,400 rows)

| Column | Meaning |
|---|---|
| `order_id` | order identifier (12,000 unique values; 400 rows are exact duplicates) |
| `customer_id` | customer, joins to `customers.csv` |
| `restaurant_id` | restaurant, joins to `restaurants.csv` |
| `order_ts` | order time as text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| `city` | customer city with inconsistent case, stray spaces and the spelling "Bangalore" |
| `items` | number of items in the basket (25 rows have an impossible 0) |
| `order_value_inr` | basket value in Indian Rupees; some rows stored as text such as `INR 1,240` |
| `distance_km` | restaurant-to-customer distance (some missing, 15 rows negative) |
| `prep_time_min` | kitchen preparation time in minutes (some missing) |
| `rider_load` | orders already assigned to the rider (some missing) |
| `weather` | `clear`, `rain`, `heavy_rain`, or the text `NA` for missing |
| `payment_mode` | `upi`, `card`, `cod` (cash on delivery) or `wallet` |
| `promo_used` | 1 if a promo code was applied, else 0 |
| `delivery_time_min` | delivery time in minutes; target of Part B Stage 1 (ETA) |
| `cancelled` | 1 if the order was cancelled; target of Part B Stage 2 |
| `refund_issued` | 1 if a refund was issued; recorded after the outcome, so it leaks the target |

### Other generated files

- `restaurants.csv`: 240 restaurants with `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3).
- `customers.csv`: 1,800 customers with `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments, used in Part C).
- `interactions.csv`: a separate rating panel of `user_id`, `restaurant_id`, `rating` (1 to 5); 19,694 ratings, about 92 percent sparse; `user_id` is not a `customer_id`.
- `tickets.csv`: 600 support tickets with `ticket_id`, `text`, `category` (six categories).
- `help_center.json`: 18 policy documents with `doc_id` and `text`.
- `golden_set.json`: 16 questions with the `expected_doc_id` that answers each.
- `anomaly_truth.csv`: `order_id` of the 120 orders with an injected abnormal basket; used only to score Part C detectors.
- `train.csv`, `test.csv`: the cleaned orders split 80/20 (stratified on `cancelled`, seed 42) with the `is_value_outlier` flag; missing values kept.
- `train_imputed.csv`, `test_imputed.csv`: the same split with missing values filled by training-set medians and mode.
