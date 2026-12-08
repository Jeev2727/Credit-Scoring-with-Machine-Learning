"""Preprocessing transformers (scikit-learn API, DataFrame in and out).

They are used inside the model pipelines, so they are fit on training folds only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from . import config as C


class ColumnDropper(TransformerMixin, BaseEstimator):
    """Drop columns (used for the 'no age' fairness ablation)."""

    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=[c for c in self.columns if c in X.columns])


class SentinelHandler(TransformerMixin, BaseEstimator):
    """Set the 96/98 codes in the late-payment counts to NaN.

    enabled=False leaves the values unchanged. add_flag=True adds a ``late_sentinel`` column.
    """

    def __init__(self, enabled=True, add_flag=True, codes=C.SENTINEL_CODES, columns=tuple(C.LATE_COLS)):
        self.enabled = enabled
        self.add_flag = add_flag
        self.codes = codes
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        if not self.enabled:
            return X
        X = X.copy()
        cols = [c for c in self.columns if c in X.columns]
        mask = X[cols].isin(self.codes)
        if self.add_flag:
            X["late_sentinel"] = mask.any(axis=1).astype(float)
        X[cols] = X[cols].mask(mask)
        return X


class MedianImputer(TransformerMixin, BaseEstimator):
    """Median imputation, optionally with a 'was missing' indicator per column.

    Indicators are added for the columns that had missing values at fit time.
    """

    def __init__(self, add_flags=True):
        self.add_flags = add_flags

    def fit(self, X, y=None):
        self.medians_ = X.median(numeric_only=True)
        self.flag_cols_ = [c for c in X.columns if X[c].isna().any()] if self.add_flags else []
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.flag_cols_:
            X[f"{c}_missing"] = X[c].isna().astype(float)
        return X.fillna(self.medians_)


class Standardizer(TransformerMixin, BaseEstimator):
    """z-scoring that keeps DataFrame column names (binary columns are left as-is)."""

    def fit(self, X, y=None):
        self.mean_ = X.mean()
        self.std_ = X.std(ddof=0).replace(0, 1.0)
        binary = [c for c in X.columns if set(np.unique(X[c].dropna())) <= {0.0, 1.0}]
        self.mean_[binary] = 0.0
        self.std_[binary] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_
