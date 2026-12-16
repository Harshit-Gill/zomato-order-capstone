# Decision records and risk register

## DR-1: Exclude `prep_time_min`, keep `rider_load`
- **Context:** both columns predict delivery time and cancellation. The leakage register must say whether each is known when the ETA is shown and the order is scored.
- **Decision:** exclude the actual `prep_time_min` (it is only known after the food is ready) and use the restaurant's historical `avg_prep_min` instead. Keep `rider_load`, which dispatch knows at order time.
- **Consequence:** ETA RMSE is somewhat higher than with the leaky column, but the offline score is honest, and the API can be served with exactly the same features.

## DR-2: Serve the logistic regression for cancel risk, not XGBoost or the neural network
- **Context:** in stratified CV the five imbalance approaches tied (PR-AUC 0.25 to 0.26). The neural challenger scored PR-AUC 0.29 and cost INR 5,694 per 1,000 orders on test.
- **Decision:** serve the default logistic regression (highest mean CV PR-AUC; test PR-AUC 0.335, cost INR 5,255) with a cost-based threshold of 0.12.
- **Consequence:** an explainable, 3.5 KB model with no PyTorch at serving time. If more data arrives, revisit XGBoost, the near-tied runner-up.

## DR-3: Use the brief's free fallbacks for the language model and embeddings
- **Context:** huggingface.co was unreachable from the build machine, so Qwen 2.5, MiniLM and any cross-encoder could not be downloaded.
- **Decision:** use a deterministic stub with the same function signatures, TF-IDF (stop-words removed) as the dense stand-in, and report row (d) = row (c). Environment switches enable the real models where they can be downloaded.
- **Consequence:** fully reproducible Part D numbers. Answers are verbatim policies (perfectly grounded but not conversational). Semantic mismatches such as "erase my data" are missed and fall back to a refusal.

## DR-4: Log no identifiers
- **Context:** the API receives order details, and support questions can contain personal data.
- **Decision:** the prediction log stores only timestamp, endpoint, model version, prediction, confidence and latency.
- **Consequence:** the log can be shared for monitoring without privacy review. Tracing a single customer's prediction is not possible without adding a pseudonymous request id.

## Risk register

| risk | likelihood | impact | mitigation | owner |
|---|---|---|---|---|
| Input drift (for example new cities or longer distances) degrades ETA | medium | high | weekly PSI/KS checks; retraining rule in the Part E report; release gates | ML engineer |
| Cancel flag treats cities differently (selection ratio 0.67) | medium | medium | monitor per-city rates monthly; test removing city or per-city thresholds | ML engineer + ops |
| Assistant quotes an irrelevant policy with confidence (Q1-type cascade) | medium | medium | similarity threshold; judge-based monitoring; human handover link | support lead |
| Prompt injection bypasses both guard levels | low | high | two-level guard; output guard masks personal data; refusals by default | security |
| Pickle files tampered with | low | high | load models only from the repository; SHA-256 recorded in the reports | ML engineer |
| Synthetic training data does not reflect live behaviour | high | high | shadow-deploy on live traffic before any customer-facing use | product |
