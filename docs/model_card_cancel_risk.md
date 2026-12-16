# Model card: cancellation-risk classifier

**Model:** `models/cancel_pipeline.joblib`, a scikit-learn pipeline: `build_features` -> imputation, scaling and one-hot encoding (drop="first") -> logistic regression (default settings). Decision threshold **0.12** (`models/cancel_threshold.json`), chosen by business cost on training out-of-fold probabilities. Trained by `scripts/partB_cancel.py`.

## Intended use
Flag orders that are likely to be cancelled at the moment they are placed, so operations can send a confirmation message (medium risk) or call the customer (high risk) before dispatching a rider. It is meant to support a human process, not to refuse or delay anyone's order automatically.

## Training data
`data/train.csv`: 9,568 synthetic orders, 626 cancelled (6.5%). Leak-free features only: `refund_issued` and `delivery_time_min` are excluded (they are known only after the outcome), and so is `prep_time_min`.

## Metrics (held-out test set, 2,392 orders, 157 cancellations)
| metric | value |
|---|---|
| PR-AUC | 0.335 (no-skill level 0.066) |
| ROC-AUC | 0.808 |
| at threshold 0.12: recall / precision | 0.54 / 0.25 |
| cost at 0.12 (INR per 1,000 orders) | 5,255 (vs 7,168 at threshold 0.5, and 7,876 if nothing is flagged) |

By city (threshold 0.12): selection rate 0.12 (Delhi) to 0.19 (Mumbai), recall 0.48 to 0.62. The selection ratio of 0.67 is below 0.80 and therefore flagged (see the Part E report).

## Limitations
- Weak signal: most flagged orders are not cancelled (precision 0.25), and almost half of the cancellations are missed.
- Each city has only 25 to 41 test cancellations, so the per-city figures are noisy.
- Synthetic, four-month data. The threshold depends on the assumed costs (INR 120 / INR 15) and must be recomputed if they change.

## Ethical considerations
- Cash on delivery is a strong driver. A flag must never lead to refusing COD or the order itself, which could disadvantage customers without digital payments.
- City is a model feature and selection rates differ by city. Monitor the gap and consider removing city or using per-city thresholds.
- Customers who are called should experience it as a service, not an accusation. Agents can override the flag.
- Logs store no identifiers. SHAP explanations are available for the tree challenger if an individual decision is questioned.
