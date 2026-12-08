"""Fake data with the same columns and quirks as cs-training.csv, for smoke tests only.

The feature-label relationships are made up, so don't report results computed on it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit

from . import config as C


def make_synthetic(n: int = 150_000, seed: int = C.SEED, prevalence: float = 0.0668) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.normal(size=n)                                     # latent credit quality

    age = np.clip(rng.normal(52, 14.8, n) - 2.0 * r, 21, 103).round()
    age[rng.integers(n)] = 0                                   # one impossible age

    comp = rng.choice(4, size=n, p=[0.33, 0.50, 0.15, 0.02])
    util = np.select(
        [comp == 0, comp == 1, comp == 2, comp == 3],
        [rng.beta(0.5, 8, n), rng.beta(1.5, 2, n), rng.beta(5, 1, n), 1 + rng.exponential(0.6, n)])
    util = np.clip(util + 0.10 * np.maximum(r, 0) * rng.random(n), 0, None)
    huge = rng.random(n) < 0.002
    util[huge] = np.exp(rng.normal(7, 1.5, huge.sum()))

    late_30 = rng.poisson(np.exp(-2.1 + 0.9 * r))
    late_60 = rng.poisson(np.exp(-3.4 + 1.0 * r))
    late_90 = rng.poisson(np.exp(-3.3 + 1.1 * r))

    income = np.round(np.exp(rng.normal(8.6, 0.6, n) - 0.12 * r), -1)
    income[rng.random(n) < 0.01] = 0
    dependents = rng.poisson(0.75, n).astype(float)
    open_lines = rng.poisson(np.exp(2.05 - 0.05 * r)).astype(float)
    real_estate = rng.poisson(np.clip(0.4 + 0.012 * (age - 20) - 0.15 * r, 0.05, None)).astype(float)
    debt_ratio = np.clip(rng.gamma(1.6, 0.22, n) + 0.05 * r, 0, None)

    logit = (1.05 * r + 1.6 * np.minimum(util, 1.3) + 0.30 * np.minimum(late_30, 6)
             + 0.45 * np.minimum(late_60, 5) + 0.55 * np.minimum(late_90, 5)
             - 0.018 * (age - 50) - 0.25 * (np.log1p(income) - 8.6)
             + 0.07 * dependents + 0.45 * (open_lines <= 1) + 0.03 * np.maximum(open_lines - 15, 0)
             + 0.30 * (real_estate >= 4) - 0.12 * (real_estate.clip(0, 2) == 1)
             + 0.35 * (debt_ratio > 1.0))
    b = brentq(lambda b0: expit(b0 + logit).mean() - prevalence, -20, 5)
    y = (rng.random(n) < expit(b + logit)).astype(int)

    # 96 / 98 sentinel rows: all three late columns carry the code, default ~ 55 %.
    sent = rng.random(n) < 0.0018
    code = np.where(rng.random(n) < 0.02, 96, 98)
    for arr in (late_30, late_60, late_90):
        arr[sent] = code[sent]
    y[sent] = (rng.random(sent.sum()) < 0.55).astype(int)
    util[sent] = rng.beta(5, 1, sent.sum())

    # Missing income (~19.8 %); when income is missing DebtRatio holds a dollar amount.
    miss_inc = rng.random(n) < 0.198
    income[miss_inc] = np.nan
    debt_ratio[miss_inc] = np.where(rng.random(miss_inc.sum()) < 0.25, 0.0,
                                    np.round(np.exp(rng.normal(6.8, 1.6, miss_inc.sum()))))
    # Missing dependents (~2.6 %) only where income is missing, as in the real file.
    idx = np.flatnonzero(miss_inc)
    dependents[rng.choice(idx, size=int(0.026 * n), replace=False)] = np.nan

    df = pd.DataFrame({
        "SeriousDlqin2yrs": y,
        "RevolvingUtilizationOfUnsecuredLines": util.round(6),
        "age": age.astype(int),
        "NumberOfTime30-59DaysPastDueNotWorse": late_30,
        "DebtRatio": debt_ratio.round(6),
        "MonthlyIncome": income,
        "NumberOfOpenCreditLinesAndLoans": open_lines.astype(int),
        "NumberOfTimes90DaysLate": late_90,
        "NumberRealEstateLoansOrLines": real_estate.astype(int),
        "NumberOfTime60-89DaysPastDueNotWorse": late_60,
        "NumberOfDependents": dependents,
    })
    df.index = np.arange(1, n + 1)
    return df


def write_synthetic(path=C.SYNTH_DATA_FILE, **kw) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic(**kw).to_csv(path)            # first unnamed column = id, like Kaggle


if __name__ == "__main__":
    write_synthetic()
    print("wrote", C.SYNTH_DATA_FILE)
