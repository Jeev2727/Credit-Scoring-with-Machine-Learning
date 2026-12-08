"""Post-hoc probability calibration, fit on validation split V1 only.

Candidates: 'none', 'sigmoid' (Platt scaling on the logit of the score) and 'isotonic'.
The method is chosen by 5-fold CV log-loss within V1 and then refit on all of V1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold

from . import config as C

EPS = 1e-6
METHODS = ("none", "sigmoid", "isotonic")


class Calibrator:
    def __init__(self, method="sigmoid"):
        self.method = method

    def fit(self, p, y):
        z = logit(np.clip(p, EPS, 1 - EPS))
        if self.method == "sigmoid":
            self.model_ = LogisticRegression(C=1e6, max_iter=1000).fit(z[:, None], y)
        elif self.method == "isotonic":
            self.model_ = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, p):
        if self.method == "none":
            return np.asarray(p)
        if self.method == "sigmoid":
            z = logit(np.clip(p, EPS, 1 - EPS))
            return self.model_.predict_proba(z[:, None])[:, 1]
        return self.model_.predict(p)

    def describe(self):
        if self.method == "sigmoid":
            return f"Platt: a={self.model_.coef_[0, 0]:.3f}, b={self.model_.intercept_[0]:.3f}"
        return self.method


def select_calibrator(p, y, folds=C.CV_FOLDS, seed=C.SEED):
    """Return (fitted calibrator on all of V1, table of CV scores)."""
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed)
    rows = []
    for m in METHODS:
        b, ll = [], []
        for tr, te in cv.split(p, y):
            q = Calibrator(m).fit(p[tr], y[tr]).transform(p[te])
            b.append(brier_score_loss(y[te], q))
            ll.append(log_loss(y[te], np.clip(q, EPS, 1 - EPS)))
        rows.append(dict(method=m, cv_brier=np.mean(b), cv_logloss=np.mean(ll)))
    tab = pd.DataFrame(rows)
    best = tab.loc[tab["cv_logloss"].idxmin(), "method"]
    tab["chosen"] = tab["method"] == best
    return Calibrator(best).fit(p, y), tab
