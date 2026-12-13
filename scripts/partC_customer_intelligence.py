"""Part C: customer segmentation, anomaly detection and an item-based recommender.

Run from the repository root:
    PYTHONPATH=. python scripts/partC_customer_intelligence.py

Writes the generated tables inside reports/partC_customer_intelligence.md.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.customer_intel import ItemCF, detection_scores, dunn_index
from src.report_utils import md_table, write_auto_section

SEED = 42
REPORT = "reports/partC_customer_intelligence.md"
np.random.seed(SEED)

# ==========================================================================
# 1. Segmentation: K-Means for K = 2..7 on the four standardised behaviours
# ==========================================================================
customers = pd.read_csv("data/customers.csv")
BEHAVIOUR = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
X = StandardScaler().fit_transform(customers[BEHAVIOUR])

k_rows, models = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    models[k] = km
    k_rows.append({"K": k, "WCSS": float(km.inertia_), "Dunn index": dunn_index(X, km.labels_)})
k_df = pd.DataFrame(k_rows)
k_df["WCSS drop vs K-1"] = (-k_df["WCSS"].diff()).fillna(0.0)
print("K table:\n" + k_df.round(4).to_string(index=False))

# Choice rule: the elbow (largest drop in WCSS, i.e. where the curve bends) and
# the highest Dunn index should agree; we take the K with the highest Dunn index.
CHOSEN_K = int(k_df.loc[k_df["Dunn index"].idxmax(), "K"])
elbow_k = int(k_df.loc[k_df["WCSS drop vs K-1"].idxmax(), "K"])
print(f"Chosen K = {CHOSEN_K} (highest Dunn index); largest WCSS drop arrives at K = {elbow_k}")

# ==========================================================================
# 2. Segment profiles (unscaled means) and PCA
# ==========================================================================
km = models[CHOSEN_K]
customers["segment"] = km.labels_
profile = (customers.groupby("segment")[BEHAVIOUR].mean()
           .assign(size=customers.groupby("segment").size()).reset_index())
profile = profile[["segment", "size"] + BEHAVIOUR]
print("Segment profiles:\n" + profile.round(3).to_string(index=False))

pca = PCA(random_state=SEED).fit(X)
evr = pca.explained_variance_ratio_
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
assert abs(evr.sum() - 1) < 1e-6
centroids_2d = pca.transform(km.cluster_centers_)[:, :2]
print(f"PCA explained variance ratio {np.round(evr, 4).tolist()} | components for 95%: {n95}")

# ==========================================================================
# 3. Anomaly detection on the cleaned orders (train + test together)
# ==========================================================================
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth_all = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth = truth_all & set(orders["order_id"])          # injected anomalies that survived cleaning
IF_FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
for c in IF_FEATURES:
    orders[c] = orders[c].fillna(orders[c].median())
value = orders["order_value_inr"]

z = (value - value.mean()) / value.std()
z_ids = orders.loc[z.abs() > 3, "order_id"]
q1, q3 = value.quantile([0.25, 0.75])
iqr = q3 - q1
iqr_ids = orders.loc[(value < q1 - 1.5 * iqr) | (value > q3 + 1.5 * iqr), "order_id"]


def iforest_ids(contamination):
    iso = IsolationForest(contamination=contamination, random_state=SEED).fit(orders[IF_FEATURES])
    return orders.loc[iso.predict(orders[IF_FEATURES]) == -1, "order_id"]


anom = pd.DataFrame([
    {"method": "z-score (|z| > 3) on order_value_inr", **detection_scores(z_ids, truth)},
    {"method": f"IQR rule on order_value_inr (fences {q1 - 1.5 * iqr:.0f}, {q3 + 1.5 * iqr:.0f})",
     **detection_scores(iqr_ids, truth)},
    {"method": "isolation forest (contamination 0.01, 5 features)", **detection_scores(iforest_ids(0.01), truth)},
])
sens = pd.DataFrame([{"contamination": c, **detection_scores(iforest_ids(c), truth)} for c in [0.005, 0.01, 0.02]])
value_skew = float(stats.skew(value))
print(f"Anomaly truth: {len(truth_all)} injected, {len(truth)} remain after cleaning, out of {len(orders)} orders")
print("Detectors:\n" + anom.round(4).to_string(index=False))
print("Isolation-forest contamination sensitivity:\n" + sens.round(4).to_string(index=False))

# ==========================================================================
# 4. Item-based collaborative filtering
# ==========================================================================
ratings = pd.read_csv("data/interactions.csv")
N_USERS, N_ITEMS = 3000, 80
sparsity = 1 - len(ratings) / (N_USERS * N_ITEMS)
observed_sparsity = 1 - len(ratings) / (ratings.user_id.nunique() * ratings.restaurant_id.nunique())
r_train, r_test = train_test_split(ratings, test_size=0.2, random_state=SEED)

cf = ItemCF(N_ITEMS, k=10).fit(r_train)
pred_cf = np.array([cf.predict(u, i) for u, i in zip(r_test.user_id, r_test.restaurant_id)])
rmse_global = float(np.sqrt(((r_test.rating - cf.global_mean) ** 2).mean()))
rmse_cf = float(np.sqrt(((r_test.rating - pred_cf) ** 2).mean()))
print(f"Ratings {len(ratings)}, sparsity {sparsity:.4f} | test RMSE: global mean {rmse_global:.4f}, "
      f"item-based {rmse_cf:.4f}")

cf_all = ItemCF(N_ITEMS, k=10).fit(ratings)           # refit on all ratings for the final lists
recs = []
for u in [1, 2, 3]:
    rated = set(ratings.loc[ratings.user_id == u, "restaurant_id"])
    top = cf_all.recommend(u, rated, n=5)
    assert not set(top.restaurant_id) & rated
    recs.append({"user_id": u, "ratings given": len(rated), "user mean": cf_all.user_mean[u],
                 "top-5 restaurants": ", ".join(map(str, top.restaurant_id)),
                 "predicted ratings": ", ".join(f"{p:.3f}" for p in top.predicted_rating)})
    print(f"User {u}: top-5 {top.restaurant_id.tolist()} predicted {top.predicted_rating.round(3).tolist()}")
recs_df = pd.DataFrame(recs)

# ==========================================================================
# Report sections
# ==========================================================================
write_auto_section(REPORT, "k_table", "\n\n".join([
    md_table(k_df),
    f"Largest WCSS drop arrives at **K = {elbow_k}**; highest Dunn index at **K = {CHOSEN_K}**. **Chosen K = {CHOSEN_K}.**",
]))
write_auto_section(REPORT, "profiles", "\n\n".join([
    f"**Segment sizes and unscaled means (K = {CHOSEN_K})**", md_table(profile, floatfmt="{:.3f}"),
    f"Overall means: " + ", ".join(f"{c} {customers[c].mean():.3f}" for c in BEHAVIOUR) + ".",
]))
write_auto_section(REPORT, "pca", "\n\n".join([
    md_table(pd.DataFrame({"component": [f"PC{i + 1}" for i in range(len(evr))], "explained variance ratio": evr,
                           "cumulative": np.cumsum(evr)})),
    f"Sum of ratios = {evr.sum():.6f}. Components needed to keep 95% of the variance: **{n95}**.",
    "**Cluster centroids in the first two principal components**",
    md_table(pd.DataFrame({"segment": range(CHOSEN_K), "PC1": centroids_2d[:, 0], "PC2": centroids_2d[:, 1]})),
]))
write_auto_section(REPORT, "anomaly", "\n\n".join([
    f"{len(orders)} cleaned orders (train + test); missing numeric values filled with the median. Of the "
    f"{len(truth_all)} injected anomalies, **{len(truth)}** survived Part A cleaning and form the ground truth.",
    md_table(anom),
    "**Isolation forest: contamination sensitivity**", md_table(sens),
    f"Skewness of order_value_inr on these orders: {value_skew:.2f} (Part A, training set: 10.58). "
    f"Mean {value.mean():.1f}, standard deviation {value.std():.1f}, median {value.median():.1f}.",
]))
write_auto_section(REPORT, "recommender", "\n\n".join([
    f"- Ratings: {len(ratings)}; panel of {N_USERS} users x {N_ITEMS} restaurants -> **sparsity {sparsity:.4f}** "
    f"({observed_sparsity:.4f} if only the {ratings.user_id.nunique()} users who rated anything are counted).",
    f"- Hold-out: 20% of ratings at random (seed 42): {len(r_train)} training, {len(r_test)} test ratings.",
    "| predictor | test RMSE |\n|---|---|\n"
    f"| (i) global training mean ({cf.global_mean:.4f}) | {rmse_global:.4f} |\n| (ii) item-based CF (k = 10) | {rmse_cf:.4f} |",
    "**Top-5 recommendations after refitting on all ratings** (already-rated restaurants excluded; ordered by "
    "predicted rating rounded to 6 decimals, ties to the smaller restaurant_id)",
    md_table(recs_df),
]))
print(f"Report tables written to {REPORT}")
