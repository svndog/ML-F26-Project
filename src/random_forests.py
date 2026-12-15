"""Random Forest models for the dual-phase wildfire project (STAT 6655).

Phase 1: classify whether a fire occurred (fire = 1).
Phase 2: regress ln(area + 1) on fire rows only.

Notebook:
    from src.random_forests import run_classification, run_regression
CLI (from repo root):
    python -m src.random_forests [optional/path/to/forest_fires.csv]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     train_test_split)

from src.data import (N_FOLDS, RESULTS_DIR, SEED, TEST_SIZE, get_features,
                      load_data)

CLF_GRID = {
    "n_estimators": [200, 500],
    "max_depth": [None, 5, 10],
    "min_samples_leaf": [1, 3, 5],
    "max_features": ["sqrt", 0.5],
}
REG_GRID = {
    "n_estimators": [200, 500],
    "max_depth": [None, 3, 5],
    "min_samples_leaf": [1, 5, 10],
    "max_features": ["sqrt", 0.5],
}


def run_classification(df: pd.DataFrame, param_grid: dict = CLF_GRID) -> dict:
    """Phase 1: stratified hold-out + grid-searched RF classifier."""
    X, y = df[get_features(df)], df["fire"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        param_grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(X_tr, y_tr)

    best = search.best_estimator_
    proba = best.predict_proba(X_te)[:, 1]
    pred = best.predict(X_te)
    return {
        "model": best,
        "search": search,
        "best_params": search.best_params_,
        "cv_auc": search.best_score_,
        "test_auc": roc_auc_score(y_te, proba),
        "test_accuracy": accuracy_score(y_te, pred),
        "test_f1": f1_score(y_te, pred),
        "importances": pd.Series(best.feature_importances_, index=X.columns)
                         .sort_values(ascending=False),
    }


def run_regression(df: pd.DataFrame, param_grid: dict = REG_GRID) -> dict:
    """Phase 2: RF regressor on fire rows; target is ln(area + 1)."""
    fires = df[df["fire"] == 1]
    X, y = fires[get_features(fires)], fires["log_area"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED)
    cv = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        param_grid, scoring="neg_root_mean_squared_error", cv=cv,
        n_jobs=-1).fit(X_tr, y_tr)

    best = search.best_estimator_
    pred = best.predict(X_te)
    return {
        "model": best,
        "search": search,
        "best_params": search.best_params_,
        "cv_rmse": -search.best_score_,
        "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "test_mae": mean_absolute_error(y_te, pred),
        "test_r2": r2_score(y_te, pred),
        "importances": pd.Series(best.feature_importances_, index=X.columns)
                         .sort_values(ascending=False),
    }


def scalar_metrics(res: dict) -> dict:
    """Drop the model object, search object and importances so the rest is JSON-safe."""
    return {k: v for k, v in res.items() if k not in ("model", "search", "importances")}


def main(csv_path: str | None = None) -> None:
    df = load_data(csv_path)
    clf, reg = run_classification(df), run_regression(df)
    out = {"classification": scalar_metrics(clf), "regression": scalar_metrics(reg)}
    print(json.dumps(out, indent=2, default=float))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "random_forest_metrics.json").write_text(
        json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
