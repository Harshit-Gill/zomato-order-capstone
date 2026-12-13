# Part C: Customer segmentation, anomaly detection and recommendation

> **Note to author (delete before submission):** tables between the
> `BEGIN AUTO` / `END AUTO` markers are written by
> `scripts/partC_customer_intelligence.py`. The prose outside them is a draft:
> rewrite it in your own words.

Reproduce with `PYTHONPATH=. python scripts/partC_customer_intelligence.py`.

## 1. Segmentation

The four behavioural columns of `customers.csv` (`monthly_orders`,
`avg_order_value_inr`, `promo_share`, `late_night_share`) are standardised and
clustered with K-Means (`n_init=10`, `random_state=42`) for K = 2 to 7. The
Dunn index is computed from its definition in `src/customer_intel.py`: the
smallest distance between two points in different clusters divided by the
largest distance between two points in the same cluster.

<!-- BEGIN AUTO:k_table -->
| K | WCSS | Dunn index | WCSS drop vs K-1 |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 | 0.0000 |
| 3 | 900.6426 | 0.3342 | 2686.3999 |
| 4 | 811.7905 | 0.0108 | 88.8521 |
| 5 | 741.7513 | 0.0138 | 70.0392 |
| 6 | 702.1487 | 0.0282 | 39.6027 |
| 7 | 667.2131 | 0.0282 | 34.9356 |

Largest WCSS drop arrives at **K = 3**; highest Dunn index at **K = 3**. **Chosen K = 3.**
<!-- END AUTO:k_table -->

**Choice of K (draft):** the WCSS curve has a sharp elbow at K = 3. Going from
2 to 3 clusters removes about 2,700 units of within-cluster variation, while
every later step removes less than 90, so additional clusters only split real
groups. The Dunn index agrees: it peaks at K = 3 (about 0.33) and collapses
below 0.03 from K = 4 on, because a fourth cluster cuts through a dense group
and puts near-identical customers on different sides. Both columns point to
**K = 3**.

## 2. Segment profiles and PCA

<!-- BEGIN AUTO:profiles -->
**Segment sizes and unscaled means (K = 3)**

| segment | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share |
|---|---|---|---|---|---|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 |

Overall means: monthly_orders 5.489, avg_order_value_inr 397.929, promo_share 0.231, late_night_share 0.134.
<!-- END AUTO:profiles -->

**Business names and actions (draft; segment numbers are K-Means labels with seed 42):**

| segment | business name | what defines it | recommended action |
|---|---|---|---|
| 0 | **Late-night premium spenders** | the highest basket value (about INR 650) and about 40% of orders placed late at night | keep more premium restaurants open late and staff riders for the late-night peak; promote premium late-night bundles rather than discounts |
| 1 | **Occasional budget users** | about 3 orders a month, small baskets (about INR 280), rarely use promos | win-back and habit-building nudges (for example a "3rd order this month" reward) to raise frequency |
| 2 | **Frequent deal-seekers** | about 9 orders a month, mid-size baskets, about 45% of orders use a promo | move them from per-order promo codes to a Gold-style subscription that keeps them loyal at a lower discount cost |

<!-- BEGIN AUTO:pca -->
| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Sum of ratios = 1.000000. Components needed to keep 95% of the variance: **3**.

**Cluster centroids in the first two principal components**

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.4340 | 2.2305 |
| 1 | -1.5106 | 0.0398 |
| 2 | 1.2697 | -1.2700 |
<!-- END AUTO:pca -->

**Limitation of PCA here (draft):** PCA finds straight-line directions of
maximum variance, so its components are blends of all four behaviours. They
are hard to explain to marketing ("PC1 = high value plus late night minus
frequency"), and they say nothing about which direction separates the
segments. With only four features, keeping 95 percent of the variance still
needs three components, so the reduction gains little. The 2-D picture also
hides about 6 percent of the variance in which clusters may overlap.

## 3. Anomaly detection (three methods)

<!-- BEGIN AUTO:anomaly -->
11960 cleaned orders (train + test); missing numeric values filled with the median. Of the 120 injected anomalies, **120** survived Part A cleaning and form the ground truth.

| method | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| z-score (|z| > 3) on order_value_inr | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule on order_value_inr (fences -584, 2052) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (contamination 0.01, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

**Isolation forest: contamination sensitivity**

| contamination | flagged | true_positives | precision | recall | f1 |
|---|---|---|---|---|---|
| 0.0050 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Skewness of order_value_inr on these orders: 10.46 (Part A, training set: 10.58). Mean 1019.2, standard deviation 2721.5, median 710.0.
<!-- END AUTO:anomaly -->

## 4. Sensitivity and limits

**Which method to deploy and when z-score fails (draft, at most 120 words):**
On this data the z-score rule is perfect (F1 = 1.0), the isolation forest
nearly so (0.975), and the IQR rule over-flags normal large baskets
(precision 0.77). The isolation forest is also very sensitive to the
contamination guess. I would deploy the **z-score rule**, with the isolation
forest as a second check. However, a z-score rule fails when the data are
strongly skewed and when many extreme values inflate the mean and standard
deviation (masking). Both conditions *are* present here: skewness is about
10.5, and the standard deviation (about 2,720) is nearly four times the median
(710). The rule works only because the injected baskets (INR 14,000 or more)
are far beyond even the inflated threshold of about INR 9,200.

## 5. Item-based collaborative filtering

**Neighbour rule used:** for user u and restaurant i, take the restaurants u
rated in the training data that have *positive* cosine similarity to i (on
mean-centred ratings, unrated = 0), keep at most the 10 most similar (ties go
to the smaller restaurant_id), and predict
u's mean + sum(similarity x u's centred rating) / sum(|similarity|).
Fallbacks: no positive neighbour gives u's mean, and an unseen user gives the
global training mean. Similarities and user means are fitted on the 80
percent training ratings for the RMSE figures, then refitted on all ratings
for the top-5 lists.

<!-- BEGIN AUTO:recommender -->
- Ratings: 19694; panel of 3000 users x 80 restaurants -> **sparsity 0.9179** (0.9178 if only the 2996 users who rated anything are counted).

- Hold-out: 20% of ratings at random (seed 42): 15755 training, 3939 test ratings.

| predictor | test RMSE |
|---|---|
| (i) global training mean (2.9384) | 1.1751 |
| (ii) item-based CF (k = 10) | 1.0055 |

**Top-5 recommendations after refitting on all ratings** (already-rated restaurants excluded; ordered by predicted rating rounded to 6 decimals, ties to the smaller restaurant_id)

| user_id | ratings given | user mean | top-5 restaurants | predicted ratings |
|---|---|---|---|---|
| 1 | 7 | 2.1429 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 3.0000 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 2.6667 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |
<!-- END AUTO:recommender -->

**Reading (draft):** the item-based predictor beats the global mean (lower
RMSE), because restaurants that the same users rate similarly share a cuisine
group and the method transfers that taste signal. The improvement is limited
by sparsity: about 92 percent of the matrix is empty, and each user has rated
only about 6 or 7 of the 80 restaurants. Many predictions therefore rest on one or
two neighbours, or fall back to the user's mean. User 3 shows this: with only 3
ratings and no positive-similarity neighbours for the candidates, every
prediction equals the user mean of 4.0, and the tie-break rule alone decides
the list.
