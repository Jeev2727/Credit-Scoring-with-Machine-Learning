"""Loading, auditing, cleaning and splitting the Give Me Some Credit data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def data_path(source: str):
    if source == "real":
        if not C.REAL_DATA_FILE.exists():
            raise FileNotFoundError(
                f"{C.REAL_DATA_FILE} not found. Download cs-training.csv from "
                "https://www.kaggle.com/c/GiveMeSomeCredit/data and put it in data/.")
        return C.REAL_DATA_FILE
    if source == "synthetic":
        if not C.SYNTH_DATA_FILE.exists():
            from .synth import write_synthetic
            write_synthetic()
        return C.SYNTH_DATA_FILE
    raise ValueError(f"unknown source {source!r}")


def load_raw(source: str = "real") -> pd.DataFrame:
    """Read the CSV, drop the unnamed id column and use short column names."""
    df = pd.read_csv(data_path(source))
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    missing = set(C.RENAME) - set(df.columns)
    if missing:
        raise ValueError(f"unexpected file layout, missing columns: {missing}")
    df = df.rename(columns=C.RENAME)[[C.TARGET] + C.FEATURES]
    return df.reset_index(drop=True)


def audit(df: pd.DataFrame) -> dict:
    """Facts about data quality (Section II-C), computed on the whole file as documentation.

    The default rates in here use labels from every split, so no modelling decision is
    based on them: the label-dependent analysis that informed decisions is ``label_audit``
    and ``risk_profile_check``, run on the training split only.
    """
    y = df[C.TARGET]
    out: dict = {"n_rows": int(len(df)), "n_pos": int(y.sum()), "prevalence": float(y.mean())}
    out["missing"] = {c: int(df[c].isna().sum()) for c in C.FEATURES if df[c].isna().any()}
    out["missing_frac"] = {c: v / len(df) for c, v in out["missing"].items()}
    inc_na = df["income"].isna()
    out["default_rate_income_missing"] = float(y[inc_na].mean()) if inc_na.any() else float("nan")
    out["default_rate_income_present"] = float(y[~inc_na].mean())
    dep_na = df["dependents"].isna()
    out["dependents_missing_and_income_missing"] = int((dep_na & inc_na).sum())

    sent_any = df[C.LATE_COLS].isin(C.SENTINEL_CODES).any(axis=1)
    out["sentinel_rows"] = int(sent_any.sum())
    out["sentinel_counts"] = {
        c: {int(v): int((df[c] == v).sum()) for v in C.SENTINEL_CODES} for c in C.LATE_COLS}
    out["sentinel_all_three"] = int(df[C.LATE_COLS].isin(C.SENTINEL_CODES).all(axis=1).sum())
    out["sentinel_default_rate"] = float(y[sent_any].mean()) if sent_any.any() else float("nan")
    non = df.loc[~sent_any, C.LATE_COLS]
    out["max_late_non_sentinel"] = {c: int(non[c].max()) for c in C.LATE_COLS}

    out["age_below_min"] = int((df["age"] < C.MIN_VALID_AGE).sum())
    out["duplicates"] = int(df.duplicated().sum())
    q = df[["util", "debt_ratio", "income"]].quantile([0.5, 0.99, 1.0])
    out["quantiles"] = {c: {str(k): float(v) for k, v in q[c].items()} for c in q.columns}
    out["util_gt_1"] = int((df["util"] > 1).sum())
    out["util_gt_10"] = int((df["util"] > 10).sum())
    out["debt_ratio_gt_10"] = int((df["debt_ratio"] > 10).sum())
    out["debt_ratio_gt_10_income_missing"] = int(((df["debt_ratio"] > 10) & inc_na).sum())
    out["income_zero"] = int((df["income"] == 0).sum())
    return out


def label_audit(df: pd.DataFrame) -> dict:
    """Label-dependent data-quality facts, meant to be computed on the training split only.

    These are the default rates that motivated keeping the 96/98 rows and testing
    missing-value indicators (Section II-C).
    """
    y = df[C.TARGET]
    inc_na = df["income"].isna()
    sent = df[C.LATE_COLS].isin(C.SENTINEL_CODES).any(axis=1)
    return {"n_rows": int(len(df)), "prevalence": float(y.mean()),
            "default_rate_income_missing": float(y[inc_na].mean()) if inc_na.any() else float("nan"),
            "default_rate_income_present": float(y[~inc_na].mean()),
            "sentinel_rows": int(sent.sum()),
            "sentinel_default_rate": float(y[sent].mean()) if sent.any() else float("nan")}


def risk_profile(df: pd.DataFrame, f: str) -> pd.Series:
    """Default rate per decile (continuous features) or per value, 6+ pooled (counts).

    96/98 codes and missing values are excluded. Same grouping as Figure 2.
    """
    y = df[C.TARGET]
    x = df[f]
    if f in C.LATE_COLS:
        x = x.mask(x.isin(C.SENTINEL_CODES))
    is_count = f in C.LATE_COLS or f in ("real_estate", "dependents")
    if x.nunique() > 12 and not is_count:
        return y.groupby(pd.qcut(x, 10, duplicates="drop"), observed=True).mean()
    return y.groupby(x.clip(upper=6)).mean()


def risk_profile_check(df: pd.DataFrame, min_trend: float = 0.5) -> pd.DataFrame:
    """Which features should be exempt from monotone WoE binning? (training split only)

    The binning algorithm takes the trend direction from the sign of Spearman(x, y).
    Forcing that trend is inappropriate when (i) the risk profile has no consistent trend
    (|Spearman(group index, default rate)| < ``min_trend``) or (ii) the profile's trend
    has the opposite sign to Spearman(x, y), which happens for U-shaped profiles.
    """
    from scipy.stats import spearmanr

    from .woe import DEFAULT_MONOTONIC
    rows = []
    for f in C.FEATURES:
        prof = risk_profile(df, f).to_numpy()
        trend = float(spearmanr(np.arange(len(prof)), prof).statistic)
        x = df[f].mask(df[f].isin(C.SENTINEL_CODES)) if f in C.LATE_COLS else df[f]
        ok = x.notna().to_numpy()
        rho_xy = float(spearmanr(x[ok], df[C.TARGET][ok]).statistic)
        no_trend = abs(trend) < min_trend
        sign_conflict = np.sign(trend) != np.sign(rho_xy)
        rows.append(dict(feature=f, n_groups=len(prof), profile_trend=trend, spearman_xy=rho_xy,
                         rate_min=float(prof.min()), rate_max=float(prof.max()),
                         no_trend=bool(no_trend), sign_conflict=bool(sign_conflict and not no_trend),
                         exempt_by_rule=bool(no_trend or sign_conflict),
                         exempt_in_model=DEFAULT_MONOTONIC.get(f, "auto") == "none"))
    return pd.DataFrame(rows)


def duplicate_overlap(df: pd.DataFrame, s: "Splits") -> dict:
    """Exact duplicate rows (all 11 columns) and how they fall across the four splits."""
    cols = [C.TARGET] + C.FEATURES
    key = pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
    fit = np.r_[s.train, s.val_cal, s.val_thr]
    in_group = df.duplicated(cols, keep=False).to_numpy()
    part = np.empty(len(df), dtype=object)
    for k, ix in s.as_dict().items():
        part[ix] = k
    spans = pd.Series(part[in_group]).groupby(key[in_group]).nunique()
    return {"duplicate_rows": int(df.duplicated(cols).sum()), "rows_in_groups": int(in_group.sum()),
            "groups": int(len(spans)), "groups_across_splits": int((spans > 1).sum()),
            "test_with_copy_in_train": int(np.isin(key[s.test], key[s.train]).sum()),
            "test_with_copy_in_fit": int(np.isin(key[s.test], key[fit]).sum()),
            "default_rate_in_groups": float(df.loc[in_group, C.TARGET].mean()),
            "income_missing_in_groups": float(df.loc[in_group, "income"].isna().mean())}


def test_overlap_mask(df: pd.DataFrame, s: "Splits") -> np.ndarray:
    """Boolean mask over the test split: True where the row has an exact copy in train/V1/V2."""
    cols = [C.TARGET] + C.FEATURES
    key = pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
    return np.isin(key[s.test], key[np.r_[s.train, s.val_cal, s.val_thr]])


def describe_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-feature summary for Table 1."""
    rows = []
    for c in C.FEATURES:
        s = df[c]
        rows.append(dict(feature=c, description=C.FEATURE_DESCRIPTIONS[c],
                         missing_pct=100 * s.isna().mean(), median=s.median(),
                         p99=s.quantile(0.99), max=s.max()))
    return pd.DataFrame(rows)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove only impossible records (age below 18).

    Missing values, sentinels and extreme ratios are handled later by transformers
    fit on the training split (preprocessing.py). Exact duplicates are kept because
    without a borrower id they can't be told apart from identical borrowers.
    """
    bad_age = df["age"] < C.MIN_VALID_AGE
    log = {"removed_age": int(bad_age.sum()), "n_after_cleaning": int((~bad_age).sum())}
    return df.loc[~bad_age].reset_index(drop=True), log


@dataclass
class Splits:
    train: np.ndarray
    val_cal: np.ndarray     # V1: calibration
    val_thr: np.ndarray     # V2: threshold selection
    test: np.ndarray

    def as_dict(self):
        return {"train": self.train, "val_cal": self.val_cal,
                "val_thr": self.val_thr, "test": self.test}


def make_splits(y: np.ndarray, seed: int = C.SEED) -> Splits:
    """Stratified 60 / 10 / 10 / 20 split of row indices."""
    idx = np.arange(len(y))
    rest, test = train_test_split(idx, test_size=C.TEST_FRAC, stratify=y, random_state=seed)
    val_share = C.VAL_FRAC / (1 - C.TEST_FRAC)
    train, val = train_test_split(rest, test_size=val_share, stratify=y[rest], random_state=seed + 1)
    v1, v2 = train_test_split(val, test_size=0.5, stratify=y[val], random_state=seed + 2)
    return Splits(np.sort(train), np.sort(v1), np.sort(v2), np.sort(test))


def split_summary(y: np.ndarray, s: Splits) -> pd.DataFrame:
    names = {"train": "Training (tuning by 5-fold CV)", "val_cal": "Validation V1 (calibration)",
             "val_thr": "Validation V2 (threshold)", "test": "Test (final evaluation only)"}
    rows = []
    for k, ix in s.as_dict().items():
        rows.append(dict(split=names[k], n=len(ix), share=len(ix) / len(y),
                         positives=int(y[ix].sum()), prevalence=float(y[ix].mean())))
    return pd.DataFrame(rows)
