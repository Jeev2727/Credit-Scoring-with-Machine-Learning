"""Notebook helpers. ``ensure(stage)`` runs a stage only if its outputs are missing."""
from __future__ import annotations

import warnings

import pandas as pd

from . import config as C
from . import pipeline as PL

MARKERS = {
    "data": [C.RESULTS_DIR / "data.joblib"],
    "verify": [C.TABLES_DIR / "lr_verification.csv"],
    "calibrate": [C.RESULTS_DIR / "predictions.joblib"],
    "evaluate": [C.TABLES_DIR / "test_costs.csv"],
    "explain": [C.TABLES_DIR / "permutation_importance.csv"],
    "ablate": [C.TABLES_DIR / "ablation_age.csv"],
}


def setup():
    warnings.filterwarnings("ignore", category=FutureWarning)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda v: f"{v:,.4f}")


def ensure(stage: str, source: str = "real", budget: str = "full", models=None, force=False):
    """Run ``stage`` (and the data stage) unless its outputs already exist."""
    meta = PL.meta()
    if force or meta.get("source") != source or not MARKERS["data"][0].exists():
        print(f"running stage 'data' for source={source!r}")
        PL.stage_data(source, budget)
    if stage == "data":
        return
    if stage == "tune":
        todo = [m for m in (models or C.MODEL_ORDER) if force or not (C.MODELS_DIR / f"{m}.joblib").exists()]
        if todo:
            print("tuning", todo, "(this can take a while)")
            PL.stage_tune(todo)
        return
    if force or not all(p.exists() for p in MARKERS[stage]):
        print(f"running stage {stage!r}")
        PL.STAGES[stage]()
