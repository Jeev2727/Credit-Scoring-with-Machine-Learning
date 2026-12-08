"""Logistic regression written from scratch and trained by gradient descent.

Objective (weights s_i, S = sum_i s_i; the intercept b is not penalised):

    J(w, b) = (1/S) * sum_i s_i * [ log(1 + exp(m_i)) - y_i * m_i ] + (lam / 2) * ||w||^2,
    m_i = w^T x_i + b.

Gradient:  grad = (1/S) * A^T [ s * (sigmoid(A theta) - y) ] + lam * [w; 0],  A = [X, 1].

The step is 1/L with L = lambda_max(A^T diag(s) A / S) / 4 + lam. ``accelerated=True``
uses Nesterov momentum with adaptive restart. Equivalent scikit-learn model:
LogisticRegression(C = 1 / (lam * S)), see ``to_sklearn_C``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


class GDLogisticRegression(ClassifierMixin, BaseEstimator):
    def __init__(self, lam=1e-4, max_iter=20000, tol=1e-7, accelerated=True,
                 class_weight=None, record_history=False):
        self.lam = lam
        self.max_iter = max_iter
        self.tol = tol
        self.accelerated = accelerated
        self.class_weight = class_weight
        self.record_history = record_history

    @staticmethod
    def _design(X):
        X = np.asarray(X, dtype=float)
        return np.hstack([X, np.ones((X.shape[0], 1))])

    def _weights(self, y, sample_weight):
        s = np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, float).copy()
        if self.class_weight == "balanced":
            n, n1 = len(y), y.sum()
            s *= np.where(y == 1, n / (2 * n1), n / (2 * (n - n1)))
        elif isinstance(self.class_weight, dict):
            s *= np.where(y == 1, self.class_weight[1], self.class_weight[0])
        return s

    def _loss_grad(self, theta, A, y, s, S, reg):
        m = A @ theta
        loss = np.sum(s * (np.logaddexp(0.0, m) - y * m)) / S + 0.5 * self.lam * np.sum((reg * theta) ** 2)
        grad = A.T @ (s * (expit(m) - y)) / S + self.lam * reg * theta
        return loss, grad

    def fit(self, X, y, sample_weight=None):
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        y = np.asarray(y, dtype=float)
        A = self._design(X)
        s = self._weights(y, sample_weight)
        S = s.sum()
        reg = np.r_[np.ones(A.shape[1] - 1), 0.0]

        M = (A * s[:, None]).T @ A / S
        self.lipschitz_ = 0.25 * np.linalg.eigvalsh(M).max() + self.lam
        step = 1.0 / self.lipschitz_

        theta = np.zeros(A.shape[1])
        z, t = theta.copy(), 1.0
        history, converged = [], False
        for it in range(1, self.max_iter + 1):
            loss_z, g = self._loss_grad(z, A, y, s, S, reg)
            if np.max(np.abs(g)) < self.tol:
                theta, converged = z, True
                break
            theta_new = z - step * g
            if self.accelerated:
                t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
                # adaptive restart (O'Donoghue & Candes, 2015) when momentum points uphill
                if g @ (theta_new - theta) > 0:
                    t_new, z = 1.0, theta_new
                else:
                    z = theta_new + ((t - 1) / t_new) * (theta_new - theta)
                t = t_new
            else:
                z = theta_new
            theta = theta_new
            if self.record_history:
                history.append(loss_z)
        self.n_iter_ = it
        self.converged_ = converged
        self.coef_ = theta[:-1][None, :]
        self.intercept_ = np.array([theta[-1]])
        self.classes_ = np.array([0, 1])
        self.final_loss_, g = self._loss_grad(theta, A, y, s, S, reg)
        self.final_grad_norm_ = float(np.max(np.abs(g)))
        self.loss_history_ = np.array(history)
        self.sum_weights_ = S
        return self

    def decision_function(self, X):
        return np.asarray(X, dtype=float) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        p = expit(self.decision_function(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def to_sklearn_C(self):
        return 1.0 / (self.lam * self.sum_weights_)
