"""Drift detection (Part E task 5): Kolmogorov-Smirnov test and Population Stability Index.

PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share)
  * bins: 10 bins whose edges are the REFERENCE quantiles; duplicate edges are dropped
    (features with few distinct values get fewer bins; promo_used collapses to 1 bin)
  * 1e-4 is added to empty bins
  * missing values are ignored for numeric inputs; for weather, missing is its own category
Flags: PSI < 0.1 no drift, 0.1 to 0.2 monitor, > 0.2 significant drift.
"""
import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}   # excluded by the Part B leakage register, still monitored as an input
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _psi(expected_share: np.ndarray, actual_share: np.ndarray) -> float:
    e = np.where(expected_share == 0, EPS, expected_share)
    a = np.where(actual_share == 0, EPS, actual_share)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(reference: pd.Series, current: pd.Series, n_bins: int = 10):
    """Return (psi, number of bins actually used)."""
    ref, cur = reference.dropna().to_numpy(), current.dropna().to_numpy()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:                           # a single distinct value -> one bin, PSI 0
        return 0.0, 1
    inner = edges[1:-1]                          # outer edges become -inf / +inf so nothing falls outside
    n_used = len(inner) + 1
    ref_share = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=n_used) / len(ref)
    cur_share = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=n_used) / len(cur)
    return _psi(ref_share, cur_share), n_used


def psi_categorical(reference: pd.Series, current: pd.Series, categories=WEATHER_CATEGORIES) -> float:
    ref = reference.fillna("missing").value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    cur = current.fillna("missing").value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    return _psi(ref, cur)


def flag(psi: float) -> str:
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in NUMERIC_INPUTS:
        ks = stats.ks_2samp(reference[col].dropna(), current[col].dropna())
        psi, bins = psi_numeric(reference[col], current[col])
        rows.append({"feature": col + (" (not a model feature)" if col in NOT_MODEL_FEATURES else ""),
                     "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue), "bins used": bins,
                     "PSI": psi, "flag": flag(psi)})
    psi_w = psi_categorical(reference["weather"], current["weather"])
    rows.append({"feature": "weather (categorical)", "KS statistic": np.nan, "KS p-value": np.nan,
                 "bins used": len(WEATHER_CATEGORIES), "PSI": psi_w, "flag": flag(psi_w)})
    return pd.DataFrame(rows)


def shifted_copy(test: pd.DataFrame, seed: int = 42) -> tuple:
    """distance_km + 4, and relabel rows of every other weather value (missing included)
    to heavy_rain at random until heavy_rain is exactly 25% of the rows (rounded)."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4
    target = int(round(0.25 * len(shifted)))
    is_heavy = shifted["weather"] == "heavy_rain"
    need = target - int(is_heavy.sum())
    rng = np.random.default_rng(seed)
    candidates = shifted.index[~is_heavy].to_numpy()
    chosen = rng.choice(candidates, size=need, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted, need, target
