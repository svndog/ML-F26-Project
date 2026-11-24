"""Logistic / Ridge regression baselines for the dual-phase wildfire project (STAT 6655).

Phase 1: L2-regularised logistic regression, classify whether a fire occurred (fire = 1).
Phase 2: Ridge regression on ln(area + 1), fire rows only.

These are the linear benchmarks. They use the same split, seed and folds as
src/random_forests.py, so the metrics are directly comparable.

Unlike the tree models, linear models need:
  * scaled numeric inputs (StandardScaler), and
  * month / day one-hot encoded, since their 1-12 / 1-7 codes are not linear scales.

Notebook:
    from src.logistic_ridge import run_classification, run_regression
CLI (from repo root):
    python -m src.logistic_ridge [optional/path/to/forest_fires.csv]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error,
                             r2_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, KFold, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import (N_FOLDS, RESULTS_DIR, SEED, TEST_SIZE, get_features,
                      load_data)

CATEGORICAL = ["month", "day"]
CLF_GRID = {"clf__C": np.logspace(-3, 2, 12)}      # smaller C = stronger L2 penalty
REG_GRID = {"reg__alpha": np.logspace(-2, 4, 25)}  # larger alpha = stronger L2 penalty


def _preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = [c for c in features if c not in CATEGORICAL]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def _coefficients(pipe: Pipeline, coef: np.ndarray) -> pd.Series:
    names = pipe.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    s = pd.Series(np.ravel(coef), index=names)
    return s.reindex(s.abs().sort_values(ascending=False).index)


def run_classification(df: pd.DataFrame, param_grid: dict = CLF_GRID) -> dict:
    """Phase 1: stratified hold-out + grid-searched logistic regression."""
    feats = get_features(df)
    X, y = df[feats], df["fire"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    pipe = Pipeline([("prep", _preprocessor(feats)),
                     ("clf", LogisticRegression(max_iter=5000))])
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, param_grid, scoring="roc_auc", cv=cv,
                          n_jobs=-1).fit(X_tr, y_tr)

    best = search.best_estimator_
    proba = best.predict_proba(X_te)[:, 1]
    pred = best.predict(X_te)
    return {
        "model": best,
        "best_params": {"C": float(search.best_params_["clf__C"])},
        "cv_auc": search.best_score_,
        "test_auc": roc_auc_score(y_te, proba),
        "test_accuracy": accuracy_score(y_te, pred),
        "test_f1": f1_score(y_te, pred),
        "majority_class_accuracy": float(max(y_te.mean(), 1 - y_te.mean())),
        "confusion_matrix": confusion_matrix(y_te, pred).tolist(),
        "coefficients": _coefficients(best, best.named_steps["clf"].coef_),
        "y_test": y_te.to_numpy(),
        "proba_test": proba,
        "cv_curve": pd.Series(search.cv_results_["mean_test_score"],
                              index=param_grid["clf__C"], name="cv_auc"),
    }


def run_regression(df: pd.DataFrame, param_grid: dict = REG_GRID) -> dict:
    """Phase 2: Ridge on fire rows; target is ln(area + 1) (already in log_area)."""
    fires = df[df["fire"] == 1]
    feats = get_features(fires)
    X, y = fires[feats], fires["log_area"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED)
    pipe = Pipeline([("prep", _preprocessor(feats)), ("reg", Ridge())])
    cv = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, param_grid,
                          scoring="neg_root_mean_squared_error", cv=cv,
                          n_jobs=-1).fit(X_tr, y_tr)

    best = search.best_estimator_
    pred = best.predict(X_te)
    return {
        "model": best,
        "best_params": {"alpha": float(search.best_params_["reg__alpha"])},
        "cv_rmse": -search.best_score_,
        "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "test_mae": mean_absolute_error(y_te, pred),
        "test_r2": r2_score(y_te, pred),
        # Null model: always predict the training mean of ln(area + 1)
        "mean_only_test_rmse": float(np.sqrt(mean_squared_error(
            y_te, np.full(len(y_te), y_tr.mean())))),
        "coefficients": _coefficients(best, best.named_steps["reg"].coef_),
        "y_test": y_te.to_numpy(),
        "pred_test": pred,
        "cv_curve": pd.Series(-search.cv_results_["mean_test_score"],
                              index=param_grid["reg__alpha"], name="cv_rmse"),
    }


_NON_JSON = ("model", "coefficients", "y_test", "proba_test", "pred_test",
             "cv_curve")


def scalar_metrics(res: dict) -> dict:
    """Drop model objects and arrays so the rest is JSON-safe."""
    return {k: v for k, v in res.items() if k not in _NON_JSON}


def main(csv_path: str | None = None) -> None:
    df = load_data(csv_path)
    clf, reg = run_classification(df), run_regression(df)
    out = {"classification": scalar_metrics(clf), "regression": scalar_metrics(reg)}
    print(json.dumps(out, indent=2, default=float))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "logistic_ridge_metrics.json").write_text(
        json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
