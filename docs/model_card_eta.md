# Model card: delivery-time (ETA) estimate

**Model:** `models/eta_pipeline.joblib`, a scikit-learn pipeline: `build_features` -> imputation, scaling and one-hot encoding (drop="first") -> Lasso regression (alpha about 0.013, chosen by 5-fold CV). Trained by `scripts/partB_eta.py`.

## Intended use
Show customers an estimated delivery time, in minutes, when they place an order on the platform's five cities. It is meant as decision support for the customer's expectation, not for rider pay, penalties or any decision about an individual rider or restaurant.

## Training data
`data/train.csv`: 9,568 cleaned synthetic orders (Jan to Apr 2026, five cities), the 80 percent stratified split of Part A. The features are those known when the order is placed: distance, rider load, items, order value, promo, hour (cyclical), peak-hour flag, restaurant frequency, restaurant rating, average prep time and price tier, distance x rain, city, weather, payment mode, cuisine and distance band. The actual `prep_time_min` is excluded because it is only known after cooking.

## Metrics (held-out test set, 2,392 orders)
| metric | value |
|---|---|
| RMSE | 5.56 min (baseline that predicts the mean: 14.75 min, so 62% better) |
| MAE | 4.15 min |
| R2 | 0.858 |

By segment (RMSE): short trips up to 3 km 4.35, medium 3 to 7 km 4.94, long trips above 7 km 6.28, **distance missing 14.07** (91 orders); cities 5.34 (Bengaluru) to 6.22 (Pune).

## Limitations
- Errors grow with distance, and are very large when the distance is missing (it is filled with the median).
- Trained on four months of synthetic data: no festivals, strikes, new cities or menu changes.
- A linear model: it assumes effects add up (for example, rain adds the same minutes in every city).

## Ethical considerations
- An optimistic estimate shifts frustration onto riders. Show a range that widens with distance rather than one number.
- Do not use the model to judge or penalise riders or restaurants: it was not designed or validated for that.
- No personal data is needed at prediction time, and the API logs no identifiers.
