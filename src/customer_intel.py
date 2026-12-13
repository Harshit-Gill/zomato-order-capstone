"""Reusable pieces for Part C: the Dunn index, anomaly scoring and the item-based recommender."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Dunn index computed from its definition.

    numerator   = smallest distance between two points that are in DIFFERENT clusters
    denominator = largest distance between two points that are in the SAME cluster
    Higher is better (compact clusters that are far apart).
    """
    clusters = [X[labels == k] for k in np.unique(labels)]
    max_intra = max(pdist(c).max() if len(c) > 1 else 0.0 for c in clusters)
    min_inter = min(cdist(a, b).min()
                    for i, a in enumerate(clusters) for b in clusters[i + 1:])
    return float(min_inter / max_intra)


def detection_scores(flagged_ids, true_ids) -> dict:
    """Flagged count, true positives, precision, recall and F1 of an anomaly detector."""
    flagged, truth = set(flagged_ids), set(true_ids)
    tp = len(flagged & truth)
    precision = tp / len(flagged) if flagged else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"flagged": len(flagged), "true_positives": tp, "precision": precision, "recall": recall, "f1": f1}


class ItemCF:
    """Item-based collaborative filtering with mean-centred ratings and cosine similarity.

    fit(ratings): ratings has columns user_id, restaurant_id, rating.
      * each user's mean is taken over that user's ratings in `ratings`
      * the user x restaurant matrix holds centred ratings, unrated = 0
      * similarity between two restaurants = cosine of their centred columns
    predict(u, i): u's mean + sum(sim * centred rating) / sum(|sim|) over the (at
      most) k restaurants u rated that have POSITIVE similarity to i, chosen by
      highest similarity with ties broken by smaller restaurant_id. No such
      neighbour -> u's mean; u never seen -> the global mean.
    """

    def __init__(self, n_items: int, k: int = 10):
        self.n_items, self.k = n_items, k

    def fit(self, ratings: pd.DataFrame):
        self.global_mean = float(ratings["rating"].mean())
        self.user_mean = ratings.groupby("user_id")["rating"].mean().to_dict()
        # per user: arrays of rated item indices (0-based) and centred ratings
        self.user_items = {}
        users = sorted(self.user_mean)
        self.uidx = {u: n for n, u in enumerate(users)}
        R = np.zeros((len(users), self.n_items))
        for u, grp in ratings.groupby("user_id"):
            items = grp["restaurant_id"].to_numpy() - 1
            centred = grp["rating"].to_numpy() - self.user_mean[u]
            R[self.uidx[u], items] = centred
            self.user_items[u] = (items, centred)
        norms = np.linalg.norm(R, axis=0)
        denom = np.outer(norms, norms)
        with np.errstate(invalid="ignore", divide="ignore"):
            self.sim = np.where(denom > 0, (R.T @ R) / denom, 0.0)
        return self

    def predict(self, u: int, i: int) -> float:
        if u not in self.user_mean:
            return self.global_mean
        items, centred = self.user_items[u]
        s = self.sim[i - 1, items]
        keep = s > 0
        if not keep.any():
            return self.user_mean[u]
        items, centred, s = items[keep], centred[keep], s[keep]
        # sort by similarity descending, then restaurant id ascending; keep the top k
        order = np.lexsort((items, -s))[: self.k]
        s, centred = s[order], centred[order]
        return float(self.user_mean[u] + (s * centred).sum() / np.abs(s).sum())

    def recommend(self, u: int, rated: set, n: int = 5) -> pd.DataFrame:
        """Top-n restaurants u has not rated, by predicted rating (rounded to 6 dp), ties -> smaller id."""
        cand = [(i, round(self.predict(u, i), 6)) for i in range(1, self.n_items + 1) if i not in rated]
        cand.sort(key=lambda t: (-t[1], t[0]))
        return pd.DataFrame(cand[:n], columns=["restaurant_id", "predicted_rating"])
