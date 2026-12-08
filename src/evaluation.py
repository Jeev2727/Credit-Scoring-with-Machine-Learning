"""Evaluation: metrics, decision costs, thresholds, bootstrap CIs and DeLong tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve

EPS = 1e-12


def ece(y, p, n_bins=15):
    """Expected calibration error with equal-mass bins (probabilities are skewed)."""
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    return float(sum(len(b) * abs(y[b].mean() - p[b].mean()) for b in bins) / len(y))


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def metrics(y, p) -> dict:
    return dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                brier=brier_score_loss(y, p), log_loss=log_loss(y, np.clip(p, 1e-15, 1 - 1e-15)),
                ece=ece(y, p), ks=ks_stat(y, p))


def bayes_threshold(k: float) -> float:
    """Decline iff p >= 1 / (1 + k).

    Declining is strictly cheaper when k * p > (1 - p) * 1; at p = 1 / (1 + k) both actions
    have the same risk, and ties are declined, as in every rule below (p >= t).
    """
    return 1.0 / (1.0 + k)


def expected_cost(y, p, t, k) -> float:
    """Average cost per applicant: declined good -> 1, approved bad -> k. Decline iff p >= t."""
    decline = p >= t
    fp = np.sum(decline & (y == 0))
    fn = np.sum(~decline & (y == 1))
    return float((fp + k * fn) / len(y))


def trivial_costs(y, k) -> dict:
    pi = float(np.mean(y))
    return {"approve_all": k * pi, "decline_all": 1 - pi}


def cost_curve(y, p, k, n_grid=400):
    """Cost for every candidate threshold (quantiles of p plus the extremes)."""
    grid = np.unique(np.r_[0.0, np.quantile(p, np.linspace(0, 1, n_grid)), 1.0 + 1e-9])
    order = np.argsort(-p)
    ps, ys = p[order], y[order]
    n_bad_tot = ys.sum()
    costs = np.empty(len(grid))
    for j, t in enumerate(grid):
        m = np.searchsorted(-ps, -t, side="right")    # number declined (p >= t)
        bad_declined = ys[:m].sum()
        fp = m - bad_declined
        fn = n_bad_tot - bad_declined
        costs[j] = (fp + k * fn) / len(y)
    return grid, costs


def empirical_threshold(y, p, k) -> float:
    grid, costs = cost_curve(y, p, k)
    return float(grid[np.argmin(costs)])


def confusion_at(y, p, t) -> dict:
    d = p >= t
    return dict(decline_rate=float(d.mean()), tpr=float(d[y == 1].mean()),
                fpr=float(d[y == 0].mean()), bad_rate_approved=float(y[~d].mean()) if (~d).any() else np.nan)


def bootstrap(y, preds: dict, policies: dict, n_boot=1000, seed=0, rank_preds=None):
    """Nonparametric bootstrap over test applicants.

    policies[model] = {label: (threshold, k)}. Thresholds stay fixed. Ranking metrics
    use ``rank_preds`` (uncalibrated scores) when given. Returns one row per
    (replicate, model).
    """
    rank_preds = rank_preds or preds
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        yb = y[ix]
        for m, p in preds.items():
            pb, rb = p[ix], rank_preds[m][ix]
            rec = {"rep": b, "model": m, "roc_auc": roc_auc_score(yb, rb),
                   "pr_auc": average_precision_score(yb, rb), "brier": np.mean((pb - yb) ** 2)}
            for lab, (t, k) in policies[m].items():
                rec[f"cost_{lab}"] = expected_cost(yb, pb, t, k)
            rows.append(rec)
    return pd.DataFrame(rows)


def summarize_bootstrap(boot: pd.DataFrame, point: pd.DataFrame, alpha=0.05) -> pd.DataFrame:
    """Point estimate (full test set) with percentile CI."""
    out = []
    metrics_ = [c for c in boot.columns if c not in ("rep", "model")]
    for m, g in boot.groupby("model", sort=False):
        for met in metrics_:
            lo, hi = np.quantile(g[met], [alpha / 2, 1 - alpha / 2])
            out.append(dict(model=m, metric=met, estimate=float(point.loc[m, met]), lo=lo, hi=hi))
    return pd.DataFrame(out)


def paired_differences(boot: pd.DataFrame, point: pd.DataFrame, ref: str, alpha=0.05) -> pd.DataFrame:
    """Model minus reference, paired over the same bootstrap replicates."""
    metrics_ = [c for c in boot.columns if c not in ("rep", "model")]
    wide = boot.pivot(index="rep", columns="model")
    rows = []
    for m in boot["model"].unique():
        if m == ref:
            continue
        for met in metrics_:
            d = wide[(met, m)] - wide[(met, ref)]
            lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
            p_two = 2 * min((d <= 0).mean(), (d >= 0).mean())
            rows.append(dict(model=m, reference=ref, metric=met,
                             diff=float(point.loc[m, met] - point.loc[ref, met]),
                             lo=lo, hi=hi, p_boot=min(1.0, p_two)))
    return pd.DataFrame(rows)


def _delong_components(y, scores):
    """Fast DeLong (Sun & Xu, 2014). scores: (n_models, n)."""
    pos, neg = scores[:, y == 1], scores[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.vstack([rankdata(pos[i]) for i in range(k)])
    ty = np.vstack([rankdata(neg[i]) for i in range(k)])
    tz = np.vstack([rankdata(np.r_[pos[i], neg[i]]) for i in range(k)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, S


def delong_test(y, p1, p2):
    """Two-sided DeLong test for AUC(p1) = AUC(p2) on the same samples."""
    aucs, S = _delong_components(np.asarray(y), np.vstack([p1, p2]))
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, EPS))
    return dict(auc1=aucs[0], auc2=aucs[1], diff=aucs[0] - aucs[1], se=np.sqrt(max(var, 0)),
                z=z, p_value=2 * norm.sf(abs(z)))


def delong_ci(y, p, alpha=0.05):
    aucs, S = _delong_components(np.asarray(y), np.asarray(p)[None, :])
    se = np.sqrt(S[0, 0])
    q = norm.ppf(1 - alpha / 2)
    return aucs[0], aucs[0] - q * se, aucs[0] + q * se
