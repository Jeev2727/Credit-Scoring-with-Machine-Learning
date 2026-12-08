"""Model pipelines, hyper-parameter search spaces, tuning and scorecard scaling.

All pipelines take the same 10 original columns. Tuning is stratified 5-fold CV on
the training split (grid search for the logistic models, random search for the
ensembles), refit on log-loss.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from . import config as C
from .logreg_gd import GDLogisticRegression
from .preprocessing import ColumnDropper, MedianImputer, SentinelHandler, Standardizer
from .woe import WoEBinner

SCORING = {"nll": "neg_log_loss", "auc": "roc_auc", "ap": "average_precision", "brier": "neg_brier_score"}


def build(name: str, drop=(), class_weight=None, sentinel=True, impute_flags=True,
          rf_trees: int = 300, **params) -> Pipeline:
    """Return an unfitted pipeline.  ``params`` use Pipeline 'step__param' names."""
    steps = [("drop", ColumnDropper(columns=tuple(drop)))] if drop else []
    if name == "lr_raw":
        # no binning or sentinel handling
        steps += [("impute", MedianImputer(add_flags=False)), ("scale", Standardizer()),
                  ("lr", GDLogisticRegression(lam=1e-4, class_weight=class_weight))]
    elif name == "lr_clean":
        # used in the cleaning ablation
        steps += [("sentinel", SentinelHandler(enabled=sentinel)),
                  ("impute", MedianImputer(add_flags=impute_flags)), ("scale", Standardizer()),
                  ("lr", GDLogisticRegression(lam=1e-4, class_weight=class_weight))]
    elif name == "scorecard":
        steps += [("sentinel", SentinelHandler(add_flag=False)), ("woe", WoEBinner(min_iv=0.02)),
                  ("lr", GDLogisticRegression(lam=1e-4, class_weight=class_weight))]
    elif name == "rf":
        steps += [("sentinel", SentinelHandler(enabled=sentinel)),
                  ("impute", MedianImputer(add_flags=impute_flags)),
                  ("model", RandomForestClassifier(n_estimators=rf_trees, n_jobs=-1, random_state=C.SEED,
                                                   class_weight=class_weight, min_samples_leaf=50))]
    elif name == "hgb":
        steps += [("sentinel", SentinelHandler(enabled=sentinel)),
                  ("impute", MedianImputer(add_flags=impute_flags)),
                  ("model", HistGradientBoostingClassifier(
                      max_iter=1000, early_stopping=True, validation_fraction=0.1,
                      n_iter_no_change=30, scoring="loss", random_state=C.SEED,
                      class_weight=class_weight))]
    else:
        raise ValueError(name)
    pipe = Pipeline(steps)
    if params:
        pipe.set_params(**params)
    return pipe


SEARCH_SPACES = {
    "lr_raw": ("grid", {"lr__lam": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]}),
    "scorecard": ("grid", {"lr__lam": [1e-5, 1e-4, 1e-3, 1e-2],
                           "woe__min_bin_share": [0.02, 0.05, 0.08]}),
    "rf": ("random", {"model__max_features": [0.2, 0.33, 0.5, 0.7],
                      "model__min_samples_leaf": [5, 10, 25, 50, 100, 200],
                      "model__max_depth": [None, 8, 12, 16, 24],
                      "model__max_samples": [0.3, 0.5, 0.8, None]}),
    "hgb": ("random", {"model__learning_rate": loguniform(0.01, 0.3),
                       "model__max_leaf_nodes": randint(8, 64),
                       "model__min_samples_leaf": [20, 50, 100, 200, 400],
                       "model__l2_regularization": loguniform(1e-3, 10),
                       "model__max_features": uniform(0.5, 0.5),
                       "model__max_depth": [None, 3, 5, 8]}),
}


def search_space_table() -> pd.DataFrame:
    """Readable search spaces for the report."""
    def show(v):
        if isinstance(v, list):
            return ", ".join("None" if x is None else f"{x:g}" if isinstance(x, float) else str(x) for x in v)
        dist = v.dist.name
        a, b = v.support() if dist != "uniform" else (v.args[0], v.args[0] + v.args[1])
        if dist == "loguniform" or dist == "reciprocal":
            return f"log-uniform [{a:g}, {b:g}]"
        if dist == "randint":
            return f"integer [{int(a)}, {int(b)}]"
        return f"uniform [{a:g}, {b:g}]"
    rows = []
    for m, (kind, space) in SEARCH_SPACES.items():
        for p, v in space.items():
            rows.append(dict(model=m, search=kind, parameter=p.split("__")[1], values=show(v)))
    return pd.DataFrame(rows)


def subsample(X, y, n, seed=C.SEED):
    if n is None or n >= len(y):
        return X, y
    X2, _, y2, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X2, y2


def tune(name: str, X: pd.DataFrame, y: np.ndarray, budget: dict, verbose=0):
    """Stratified-CV hyper-parameter search on the training split only."""
    kind, space = SEARCH_SPACES[name]
    Xs, ys = subsample(X, y, budget.get("tune_rows"))
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    pipe = build(name, rf_trees=budget["rf_trees"])
    common = dict(scoring=SCORING, refit="nll", cv=cv, n_jobs=1, error_score="raise",
                  return_train_score=False, verbose=verbose)
    if kind == "grid":
        search = GridSearchCV(pipe, space, **common)
    else:
        n_iter = budget["rf_iter"] if name == "rf" else budget["hgb_iter"]
        search = RandomizedSearchCV(pipe, space, n_iter=n_iter, random_state=C.SEED, **common)
    search.fit(Xs, ys)
    if budget.get("tune_rows") is not None:          # refit the winner on all training rows
        best = build(name, rf_trees=budget["rf_trees"], **search.best_params_).fit(X, y)
    else:
        best = search.best_estimator_
    return search, best


def cv_table(search) -> pd.DataFrame:
    r = pd.DataFrame(search.cv_results_)
    keep = [c for c in r.columns if c.startswith("param_")]
    out = r[keep].copy()
    out.columns = [c.replace("param_", "").split("__")[-1] for c in keep]
    for m in SCORING:
        sign = -1 if m in ("nll", "brier") else 1
        out[f"{m}_mean"] = sign * r[f"mean_test_{m}"]
        out[f"{m}_std"] = r[f"std_test_{m}"]
    out["rank"] = r["rank_test_nll"]
    return out.sort_values("rank").reset_index(drop=True)


def score_scaling():
    factor = C.SCORE_PDO / np.log(2)
    offset = C.SCORE_BASE - factor * np.log(C.SCORE_BASE_ODDS)
    return factor, offset


def points_table(sc: Pipeline) -> pd.DataFrame:
    """Points per attribute:  points_ij = -F * beta_j * WoE_ij + (O - F * b) / m."""
    binner, lr = sc.named_steps["woe"], sc.named_steps["lr"]
    F, O = score_scaling()
    beta = dict(zip(binner.selected_, lr.coef_[0]))
    b0 = lr.intercept_[0]
    m = len(binner.selected_)
    rows = []
    for col in binner.selected_:
        t = binner.tables_[col]
        for _, r in t.iterrows():
            rows.append(dict(feature=col, bin=r["bin"], count=r["count"], event_rate=r["event_rate"],
                             woe=r["woe"], beta=beta[col],
                             points=-F * beta[col] * r["woe"] + (O - F * b0) / m))
    return pd.DataFrame(rows)


def feature_points(sc: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Unrounded points per feature (including its share of the constant); rows sum to the score."""
    binner, lr = sc.named_steps["woe"], sc.named_steps["lr"]
    F, O = score_scaling()
    W = sc[:-1].transform(X)
    m = len(binner.selected_)
    return -F * W * lr.coef_[0] + (O - F * lr.intercept_[0]) / m


def credit_score(sc: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Score = O + F * ln(odds of good) = O - F * logit(PD)."""
    F, O = score_scaling()
    p = np.clip(sc.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return O - F * logit(p)


def reason_codes(sc: Pipeline, X: pd.DataFrame, top=3) -> pd.DataFrame:
    """Adverse-action style reasons: features with the largest point shortfall."""
    binner, lr = sc.named_steps["woe"], sc.named_steps["lr"]
    F, _ = score_scaling()
    W = sc[:-1].transform(X)
    beta = pd.Series(lr.coef_[0], index=binner.selected_)
    pts = -F * W * beta                                  # feature points without the constant
    best = pd.Series({c: (-F * beta[c] * np.r_[binner.bins_[c]["woe"], binner.bins_[c]["missing_woe"]]).max()
                      for c in binner.selected_})
    short = best - pts
    rows = []
    for i, (ix, row) in enumerate(short.iterrows()):
        r = row.sort_values(ascending=False).head(top)
        rows.append({"applicant": i + 1, "score": float(credit_score(sc, X.loc[[ix]])[0]),
                     **{f"reason_{k + 1}": f"{f} (-{v:.0f} pts)" for k, (f, v) in enumerate(r.items())}})
    return pd.DataFrame(rows)
