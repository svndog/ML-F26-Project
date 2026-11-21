"""Shared config and data loading for the whole group.

Everyone should import from here (not re-implement loading) so all models
see identical data, targets, splits and seeds.

    from src.data import load_data, get_features, SEED
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# ---- Shared experiment settings (change here, changes for everyone) -------
SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 5

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"   # committed metric JSONs, one per model
KAGGLE_DATASET = "anitarostami/montesinho-forest-fire-prediction-dataset"

# The Kaggle CSV stores month/day as ALPHABETICAL codes (apr=0, aug=1, ...,
# fri=0, mon=1, ...). These maps restore calendar order (Jan=1..Dec=12,
# Mon=1..Sun=7).
_MONTHS_ALPHA = ["apr", "aug", "dec", "feb", "jan", "jul",
                 "jun", "mar", "may", "nov", "oct", "sep"]
_DAYS_ALPHA = ["fri", "mon", "sat", "sun", "thu", "tue", "wed"]
_MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec"]
_DAY_ORDER = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
MONTH_FIX = {i: _MONTH_ORDER.index(m) + 1 for i, m in enumerate(_MONTHS_ALPHA)}
DAY_FIX = {i: _DAY_ORDER.index(d) + 1 for i, d in enumerate(_DAYS_ALPHA)}

TARGET_COLS = ("log_area", "area_ha", "fire")


def download_csv() -> Path:
    """Download (or reuse the kagglehub cache of) the dataset; return CSV path."""
    import kagglehub

    folder = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    return next(folder.rglob("*.csv"))


def load_data(path: str | Path | None = None, fix_calendar: bool = True) -> pd.DataFrame:
    """Load the dataset and build the targets used by both phases.

    Columns returned
    ----------------
    log_area : the file's ``area`` column, which is ALREADY ln(area + 1)
               (regression target; do not log it again)
    area_ha  : burned area in hectares, expm1(log_area) (for reporting)
    fire     : 1 if log_area > 0 else 0 (classification target)
    month    : 1-12 calendar order (if fix_calendar)
    day      : 1-7, Mon=1 (if fix_calendar)
    """
    df = pd.read_csv(path if path is not None else download_csv())
    df = df.rename(columns={"area": "log_area"})

    if fix_calendar:
        assert df["month"].between(0, 11).all() and df["day"].between(0, 6).all(), \
            "month/day are not the 0-based alphabetical codes; skip fix_calendar"
        df["month"] = df["month"].map(MONTH_FIX)
        df["day"] = df["day"].map(DAY_FIX)

    df["area_ha"] = np.expm1(df["log_area"])
    df["fire"] = (df["log_area"] > 0).astype(int)
    return df


def get_features(df: pd.DataFrame) -> list[str]:
    """Predictor columns: everything that is not a target."""
    return [c for c in df.columns if c not in TARGET_COLS]
