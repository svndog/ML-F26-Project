"""Support Vector Machines for the dual-phase wildfire project (STAT 6655).

Phase 1: classify whether a fire occurred (fire = 1).
Phase 2: regress ln(area + 1) on fire rows only.

Notebook:
    from src.svm import run_classification, run_regression
CLI (from repo root):
    python -m src.svm [optional/path/to/forest_fires.csv]
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import optuna
from functools import partial
from sklearn.svm import SVC, SVR
from sklearn.calibration import CalibratedClassifierCV
from sklearn.experimental import enable_halving_search_cv
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (HalvingGridSearchCV, RandomizedSearchCV, cross_val_score)
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold, StratifiedKFold,
                                     train_test_split)
from scipy.stats import loguniform

from src.data import (N_FOLDS, RESULTS_DIR, SEED, TEST_SIZE, get_features,
                      load_data)

# Grid Search Params
#CLF_GRID = {
#    "estimator__kernel":["rbf"], 
#    "estimator__C": [10, 50, 100], 
#    "estimator__gamma": ["scale", 0.001, .00001]
#    }
#REG_GRID = {
#    "kernel":["rbf"], 
#     "C": [10, 50, 100], 
#   "gamma": ["scale", 0.001, .00001]
#   }

CLF_DIST = {
    "estimator__svc__kernel" : ["rbf"],
    "estimator__svc__C" : loguniform(1e-1, 1e1),
    "estimator__svc__gamma" : loguniform(1e-3, 1e-1)
    }

REG_DIST = {
    "svr__kernel" : ["rbf"],
    "svr__C" : loguniform(1e-1, 1e1),
    "svr__gamma" : loguniform(1e-1, 1e1)
    }

def objective_clf(trial, X_tr, y_tr):
  # Sample C and gamma on a logarithmic scale
  c = trial.suggest_float("C", 1e-1, 1e5, log=True)
  gamma = trial.suggest_float("gamma", 1e-6, 1e0, log=True)

  pipe = Pipeline(
      [("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", C=c, gamma=gamma))]
  )

  # Evaluate with Stratified K-Fold CV
  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
  score = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()

  return score



def run_classification_rand(df: pd.DataFrame, param_grid: dict = CLF_DIST) -> dict:
    """Phase 1: stratified hold-out + grid-searched RF classifier."""
    X, y = df[get_features(df)], df["fire"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    cv = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    #search = HalvingGridSearchCV(
    #    CalibratedClassifierCV(estimator=SVC(random_state=SEED), ensemble=False),
    #    param_grid, scoring="roc_auc", cv=cv, n_jobs=-1).fit(X_tr, y_tr)
    scaler = StandardScaler()
    pipe = Pipeline([('scaler', scaler), ('svc', SVC())])

    search = RandomizedSearchCV(
            CalibratedClassifierCV(estimator=pipe, method="sigmoid", ensemble=False),
            param_grid, scoring="roc_auc", cv=cv, n_jobs=-1, n_iter=200, random_state=SEED).fit(X_tr, y_tr)

    best = search.best_estimator_
    proba = best.predict_proba(X_te)[:, 1]
    pred = best.predict(X_te)
    return {
        "model": best,
        "best_params": search.best_params_,
        "cv_auc": search.best_score_,
        "test_auc": roc_auc_score(y_te, proba),
        "test_accuracy": accuracy_score(y_te, pred),
        "test_f1": f1_score(y_te, pred),
        #"importances": pd.Series(best.permutation_importances_, index=X.columns)
        #                 .sort_values(ascending=False),
    }
    
def run_classification_opt(df: pd.DataFrame, param_grid: dict = CLF_DIST) -> dict:
    """Phase 1: stratified hold-out + grid-searched RF classifier."""
    X, y = df[get_features(df)], df["fire"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    cv = RepeatedKFold(n_splits=N_FOLDS, n_repeats=3, random_state=SEED)

    study = optuna.create_study(
    direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(partial(objective_clf, X_tr=X_tr, y_tr=y_tr), n_trials=50)

    best_pipe = Pipeline([
        ("scaler", StandardScaler()),
        (
            "svc",
            SVC(
                kernel="rbf",
                C=study.best_params["C"],
                gamma=study.best_params["gamma"],
            ),
        ),
    ])

    calibrated_svc = CalibratedClassifierCV(
        best_pipe, method="sigmoid", ensemble=False, cv=5
    )
    best = calibrated_svc.fit(X_tr, y_tr)

    # Predict probabilities on the test set
    pred = calibrated_svc.predict(X_te)
    proba = calibrated_svc.predict_proba(X_te)[:, 1]

    return {
        "model": best,
        "best_params": study.best_params,
        "cv_auc": study.best_value,
        "study": study,
        "test_auc": roc_auc_score(y_te, proba),
        "test_accuracy": accuracy_score(y_te, pred),
        "test_f1": f1_score(y_te, pred),
        #"importances": pd.Series(best.permutation_importances_, index=X.columns)
        #                 .sort_values(ascending=False),
    }


def run_regression(df: pd.DataFrame, param_grid: dict = REG_DIST) -> dict:
    """Phase 2: SVM regressor on fire rows; target is ln(area + 1)."""
    fires = df[df["fire"] == 1]
    X, y = fires[get_features(fires)], fires["log_area"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED)
    cv = KFold(N_FOLDS, shuffle=True, random_state=SEED)
    #search = HalvingGridSearchCV(
    #    SVR(),
    #    param_grid, scoring="neg_root_mean_squared_error", cv=cv,
    #    n_jobs=-1).fit(X_tr, y_tr)
    scaler = StandardScaler()
    #X_tr_sc = scaler.fit_transform(X_tr)
    #X_te_sc = scaler.transform(X_te)
    pipe = Pipeline([('scaler', scaler), ('svr', SVR())])
    search = RandomizedSearchCV(
            pipe,
            param_grid, scoring="neg_root_mean_squared_error", cv=cv,
            n_jobs=-1, n_iter=200, random_state=SEED).fit(X_tr, y_tr)

    best = search.best_estimator_
    pred = best.predict(X_te)
    return {
        "model": best,
        "best_params": search.best_params_,
        "cv_rmse": -search.best_score_,
        "search": search,
        "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred))),
        "test_mae": mean_absolute_error(y_te, pred),
        "test_r2": r2_score(y_te, pred),
        #"importances": pd.Series(best.feature_importances_, index=X.columns)
        #                 .sort_values(ascending=False),
    }


def scalar_metrics(res: dict) -> dict:
    """Drop the model object and importances so the rest is JSON-safe."""
    return {k: v for k, v in res.items() if k not in ("model", "importances", "study", "search")}


def main(csv_path: str | None = None) -> None:
    df = load_data(csv_path)
    clf, reg = run_classification_opt(df), run_regression(df)
    out = {"classification": scalar_metrics(clf), "regression": scalar_metrics(reg)}
    print(json.dumps(out, indent=2, default=float))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "support_vector_metrics.json").write_text(
        json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)


