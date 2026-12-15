# Zomato Order Intelligence Platform (capstone)

One reproducible repository for a fictional food-delivery Order Intelligence
team: a cleaned and audited order dataset, a delivery-time (ETA) model, a
cancellation-risk classifier with a neural challenger, customer segmentation,
anomaly detection and a recommender, an LLM support assistant, and a served,
monitored API. All data is synthetic and produced by `data/generate_data.py`;
no real Zomato data, policy or system is involved.

> Status: Parts A to D complete; Part E (serving, MLOps, responsible AI) to come.

## Environment

- Python 3.12 on Linux (CPU only). Exact versions are pinned in `requirements.txt`.
- Install: `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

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

## Free-path choices (Part D)

The project was built on a machine where huggingface.co could not be reached, so the brief's documented fallbacks are used:

- **Language model:** a deterministic stub with the same function signature as the local Qwen 2.5 0.5B Instruct path (`app/llm.py`): keyword rules for triage, the top retrieved policy text for answers, a word-overlap scorer for the judge. On a machine that can download the model, `USE_LOCAL_LLM=1` switches to Qwen through transformers (greedy decoding).
- **Embeddings:** TF-IDF vectors (English stop-words removed) with cosine similarity stand in for all-MiniLM-L6-v2 and are labelled "dense (TF-IDF stand-in)" in every table (`USE_SENTENCE_TRANSFORMERS=1` uses MiniLM if it can be loaded).
- **Cross-encoder:** none could be downloaded, so re-ranked row (d) is reported as identical to hybrid row (c) (`USE_CROSS_ENCODER=1` tries `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Vector store:** ChromaDB in-process at `chroma_store/` (gitignored; rebuild with `scripts/partD_build_index.py`).

## Repository layout

| Path | Contents |
|---|---|
| `data/` | the generator, every file it writes, and the Part A split files |
| `src/` | importable modules: `cleaning.py`, `features.py`, `customer_intel.py`, `report_utils.py` |
| `scripts/` | one runnable script per Part / stage (`partA_*.py`, `partB_*.py`, ...) |
| `reports/` | one Markdown report per Part / stage |
| `experiments/` | `experiment_log.csv` (Part B Stage 1) |
| `models/` | saved pipelines, threshold and network weights |
| `prompts/`, `app/`, `guardrails/`, `mlops/`, `tests/`, `docs/` | Parts D and E |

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
