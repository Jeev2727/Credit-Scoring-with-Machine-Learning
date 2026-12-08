"""Paths, seed, split fractions, cost ratios and search budgets used by the whole project."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REAL_DATA_FILE = DATA_DIR / "cs-training.csv"            # Kaggle "Give Me Some Credit"
SYNTH_DATA_FILE = DATA_DIR / "synthetic" / "cs-training-SYNTHETIC.csv"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
TABLES_DIR = RESULTS_DIR / "tables"
REPORT_DIR = ROOT / "report"
FIG_DIR = REPORT_DIR / "figures"
GEN_DIR = REPORT_DIR / "generated"

SEED = 5644

TARGET = "default"
ORIGINAL_TARGET = "SeriousDlqin2yrs"

# Kaggle column name -> short name
RENAME = {
    "SeriousDlqin2yrs": "default",
    "RevolvingUtilizationOfUnsecuredLines": "util",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "income",
    "NumberOfOpenCreditLinesAndLoans": "open_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}
FEATURES = ["util", "age", "late_30_59", "debt_ratio", "income",
            "open_lines", "late_90", "real_estate", "late_60_89", "dependents"]
LATE_COLS = ["late_30_59", "late_60_89", "late_90"]
SENTINEL_CODES = (96, 98)
MIN_VALID_AGE = 18                       # age 0 etc. is physically impossible

FEATURE_DESCRIPTIONS = {
    "util": "Revolving utilisation of unsecured lines (balance / limit)",
    "age": "Borrower age in years",
    "late_30_59": "Times 30--59 days past due (not worse), last 2 years",
    "debt_ratio": "Monthly debt payments / monthly gross income",
    "income": "Monthly income (USD)",
    "open_lines": "Number of open credit lines and loans",
    "late_90": "Times 90+ days late",
    "real_estate": "Number of real-estate loans or lines",
    "late_60_89": "Times 60--89 days past due (not worse), last 2 years",
    "dependents": "Number of dependents (excluding self)",
}

TEST_FRAC = 0.20         # untouched until the final evaluation
VAL_FRAC = 0.20          # of the whole data set; split 50/50 into V1 and V2
# V1 (10 %) fits the calibrators, V2 (10 %) picks the thresholds.
# Hyper-parameters are tuned by stratified CV inside the 60 % training split.
CV_FOLDS = 5

# Declining a good borrower costs 1 unit; approving a borrower who defaults costs k.
COST_RATIOS = [5, 10, 20]
COST_CURVE_K = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50]

SCORE_BASE = 600         # score at the base odds
SCORE_BASE_ODDS = 50     # good:bad odds of 50:1 at the base score
SCORE_PDO = 20           # points to double the odds

MODEL_ORDER = ["lr_raw", "scorecard", "rf", "hgb"]
MODEL_LABELS = {
    "lr_raw": "LR (raw features)",
    "scorecard": "WoE scorecard",
    "rf": "Random forest",
    "hgb": "Gradient boosting",
}
MODEL_COLORS = {"lr_raw": "#7f7f7f", "scorecard": "#1f77b4",
                "rf": "#2ca02c", "hgb": "#d62728"}

# "full" was used for the report; "medium" takes about half as long;
# "fast" is a smoke test that tunes on a 30k-row subsample.
BUDGETS = {
    "full": dict(rf_iter=20, hgb_iter=30, n_boot=1000, perm_repeats=5,
                 perm_rows=None, pdp_rows=5000, ablation_rows=None,
                 ablation_folds=5, rf_trees=300, tune_rows=None),
    "medium": dict(rf_iter=10, hgb_iter=15, n_boot=500, perm_repeats=3,
                   perm_rows=None, pdp_rows=3000, ablation_rows=None,
                   ablation_folds=3, rf_trees=200, tune_rows=None),
    "fast": dict(rf_iter=3, hgb_iter=4, n_boot=150, perm_repeats=2,
                 perm_rows=6000, pdp_rows=1500, ablation_rows=25000,
                 ablation_folds=3, rf_trees=80, tune_rows=30000),
}
