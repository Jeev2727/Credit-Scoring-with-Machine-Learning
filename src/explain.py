"""Explainability for all four models, and the age / fairness analysis.

Permutation importance (drop in test ROC-AUC), partial dependence on the log-odds
scale, and the scorecard's points range per feature, all on the 10 original columns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import kendalltau
from sklearn.inspection import permutation_importance

from . import config as C
from .models import points_table


def permutation_importances(models: dict, X, y, n_repeats=5, rows=None, seed=C.SEED) -> pd.DataFrame:
    if rows is not None and rows < len(y):
        rng = np.random.default_rng(seed)
        ix = rng.choice(len(y), rows, replace=False)
        X, y = X.iloc[ix], y[ix]
    out = []
    for name, model in models.items():
        r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=n_repeats,
                                   random_state=seed, n_jobs=1)
        for f, m, s in zip(X.columns, r.importances_mean, r.importances_std):
            out.append(dict(model=name, feature=f, importance=m, std=s))
    return pd.DataFrame(out)


def pd_grid(X_ref: pd.DataFrame, feature: str, n=25) -> np.ndarray:
    x = X_ref[feature].dropna()
    if feature in C.LATE_COLS:
        x = x[~x.isin(C.SENTINEL_CODES)]
    u = np.unique(x)
    if len(u) <= 15 or feature in C.LATE_COLS + ["dependents", "real_estate"]:
        hi = max(3, int(np.quantile(x, 0.995)))
        return np.arange(0, min(hi, 12) + 1, dtype=float)
    lo, hi = np.quantile(x, [0.01, 0.98])
    if feature == "util":
        hi = min(hi, 1.2)
    return np.unique(np.quantile(x[(x >= lo) & (x <= hi)], np.linspace(0, 1, n)))


def partial_dependence_logodds(model, X: pd.DataFrame, feature: str, grid) -> np.ndarray:
    vals = []
    Xm = X.copy()
    for v in grid:
        Xm[feature] = v
        p = np.clip(model.predict_proba(Xm)[:, 1], 1e-6, 1 - 1e-6)
        vals.append(np.mean(logit(p)))
    vals = np.array(vals)
    return vals - np.interp(X[feature].median(), grid, vals)


def scorecard_ranges(sc) -> pd.DataFrame:
    pts = points_table(sc)
    g = pts.groupby("feature")["points"]
    return (g.max() - g.min()).rename("points_range").reset_index().sort_values("points_range", ascending=False)


def importance_agreement(pi: pd.DataFrame, sc_ranges: pd.DataFrame) -> pd.DataFrame:
    """Kendall's tau between the feature rankings produced by each importance measure."""
    wide = pi.pivot(index="feature", columns="model", values="importance")
    wide["scorecard_points"] = sc_ranges.set_index("feature")["points_range"].reindex(wide.index).fillna(0)
    cols = list(wide.columns)
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            tau = kendalltau(wide[a], wide[b]).statistic
            rows.append(dict(a=a, b=b, tau=tau))
    return pd.DataFrame(rows), wide


AGE_BANDS = [(18, 29), (30, 44), (45, 59), (60, 74), (75, 200)]


def age_band(age):
    labels = ["18-29", "30-44", "45-59", "60-74", "75+"]
    out = np.empty(len(age), dtype=object)
    for (lo, hi), lab in zip(AGE_BANDS, labels):
        out[(age >= lo) & (age <= hi)] = lab
    return out, labels


def age_band_table(y, age, preds: dict, thresholds: dict) -> pd.DataFrame:
    """Observed default rate, mean calibrated PD and decline rate per age band."""
    band, labels = age_band(np.asarray(age))
    rows = []
    for lab in labels:
        m = band == lab
        r = dict(band=lab, n=int(m.sum()), default_rate=float(y[m].mean()))
        for name, p in preds.items():
            r[f"pd_{name}"] = float(p[m].mean())
            r[f"decline_{name}"] = float((p[m] >= thresholds[name]).mean())
        rows.append(r)
    return pd.DataFrame(rows)
