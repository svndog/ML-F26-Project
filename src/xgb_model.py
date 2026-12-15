"""XGBoost models for the dual-phase wildfire project (STAT 6655).

Phase 1: did the fire burn >= 100 m2 (fire = 1)?  Phase 2: ln(area + 1), fire rows only.

Feature engineering, feature selection and DMatrix prep: Ewan. Optuna tuning with
xgb.cv: Kurt. Evaluation and SHAP live in src/evaluation.py (Kofi).

Notebook:
    from src.xgb_model import run_classification, run_regression
CLI (from repo root):
    python -m src.xgb_model [optional/path/to/forest_fires.csv]
"""

from __future__ import annotations

import json
import sys


import optuna
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from src.data import SEED, RESULTS_DIR, TEST_SIZE, N_FOLDS, load_data, get_features

# Only the columns present are used. The Kaggle file has no FFMC or rain,
# so the model runs on the other 10 base predictors.
BASE_FEATURES = ['X', 'Y', 'month', 'day', 'FFMC', 'DMC', 'DC', 'ISI',
                 'temp', 'RH', 'wind', 'rain']


# ---------------------------------------------------------------- features
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature frame (no target columns). Row-wise only, so it is
    safe to apply before splitting (nothing is learned from the data)."""
    cols = [c for c in BASE_FEATURES if c in df.columns]
    out = df[cols].copy()

    # Trees split on month/day codes directly, but a cyclical encoding lets
    # Dec sit next to Jan and Sun next to Mon.
    out['month_sin'] = np.sin(2 * np.pi * (df['month'] - 1) / 12)
    out['month_cos'] = np.cos(2 * np.pi * (df['month'] - 1) / 12)
    out['day_sin'] = np.sin(2 * np.pi * df['day'] / 7)
    out['day_cos'] = np.cos(2 * np.pi * df['day'] / 7)
    # day is coded Mon=1 ... Sun=7 by src.data.load_data
    out['is_weekend'] = df['day'].isin([6, 7]).astype(int)
    out['summer'] = df['month'].isin([6, 7, 8, 9]).astype(int)  # Jun-Sep (month is 1-12, Jan=1)

    # Weather interactions
    out['temp_rh_ratio'] = df['temp'] / (df['RH'] + 1)     # hot and dry
    out['wind_isi'] = df['wind'] * df['ISI']               # spread potential
    out['dc_dmc_ratio'] = df['DC'] / (df['DMC'] + 1)       # deep vs. shallow dryness
    out['drought_idx'] = df['DC'] + df['DMC']

    # Coarse spatial cell: grid is 9x9, so bin into a 3x3 of park zones
    out['zone'] = ((df['X'] - 1) // 3) * 3 + ((df['Y'] - 1) // 3)
    return out


def select_features(X_train: pd.DataFrame, y_train, task: str,
                    top_k: int | None = None, min_gain_share: float = 0.01):
    """Pick features using a quick XGBoost fit on TRAINING data only.

    Keeps the top_k features by gain if top_k is given, otherwise every
    feature whose share of total gain is >= min_gain_share.
    Returns (selected_names, full_gain_series).
    """
    params = _base_params(task)
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(X_train.columns))
    booster = xgb.train(params, dtrain, num_boost_round=100)
    gain = pd.Series(booster.get_score(importance_type='gain'))
    gain = gain.reindex(X_train.columns).fillna(0.0)
    share = (gain / gain.sum()).sort_values(ascending=False)
    keep = list(share.index[:top_k]) if top_k else list(share[share >= min_gain_share].index)
    return keep, share


# --------------------------------------------------------------- data prep
def _split(df: pd.DataFrame, task: str):
    """Train/test split. Same seed, test size and stratification as the other
    models, so the rows are identical. Phase 2 trains on fire rows only."""
    data = df[df['fire'] == 1] if task == 'regression' else df
    target = 'log_area' if task == 'regression' else 'fire'
    X = engineer_features(data)
    y = data[target]
    strat = y if task == 'classification' else None
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED, stratify=strat)


def make_dmatrix(X: pd.DataFrame, y=None) -> xgb.DMatrix:
    return xgb.DMatrix(X, label=y, feature_names=list(X.columns))


def prepare(df: pd.DataFrame, task: str, select: bool = True, top_k=None):
    """Split, (optionally) select features on train only, build DMatrix objects.

    Kurt: call this, then use `dtrain` with xgb.cv / your own grid search.
    """
    X_tr, X_te, y_tr, y_te = _split(df, task)
    selected, share = (select_features(X_tr, y_tr, task, top_k=top_k)
                       if select else (list(X_tr.columns), None))
    X_tr, X_te = X_tr[selected], X_te[selected]
    return {'dtrain': make_dmatrix(X_tr, y_tr), 'dtest': make_dmatrix(X_te, y_te),
            'X_train': X_tr, 'X_test': X_te, 'y_train': y_tr, 'y_test': y_te,
            'features': selected, 'gain_share': share}

def objective_clf(trial, dtrain, max_rounds, task):
    """Define the objective function of the Bayesian Optimization"""
    params = {
      "objective": "binary:logistic",
      "eval_metric": "auc",
      "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
      "max_depth": trial.suggest_int("max_depth", 1, 3),
      "min_child_weight": trial.suggest_int("min_child_weight", 5, 25),
      "subsample": trial.suggest_float("subsample", 0.6, 1.0),
      "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
      "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
      "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
      "gamma": trial.suggest_float("gamma", 0.0, 5.0),
      "seed": SEED,
    }

    cv = xgb.cv(params, dtrain, num_boost_round=max_rounds, nfold=N_FOLDS,
                    stratified=(task == 'classification'), early_stopping_rounds=30,
                    seed=SEED)
    # Save the optimal boosting round on the trial for final training
    best_round = int(cv["test-auc-mean"].idxmax() + 1)
    trial.set_user_attr("best_round", best_round)

    return float(cv["test-auc-mean"].max())

def objective_reg(trial, dtrain, max_rounds, task):
    """Define the objective function of the Bayesian Optimization"""
    params = {
      "objective": "reg:squarederror",
      "eval_metric": "rmse",
      "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
      "max_depth": trial.suggest_int("max_depth", 1, 5),
      "min_child_weight": trial.suggest_int("min_child_weight", 3, 25),
      "subsample": trial.suggest_float("subsample", 0.6, 1.0),
      "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
      "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
      "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
      "gamma": trial.suggest_float("gamma", 0.0, 5.0),
      "seed": SEED,
    }

    cv = xgb.cv(params, dtrain, num_boost_round=max_rounds, nfold=N_FOLDS,
                    stratified=(task == 'classification'), early_stopping_rounds=30,
                    seed=SEED)
    # Save the optimal boosting round on the trial for final training
    best_round = int(cv["test-rmse-mean"].idxmin() + 1)  # lowest RMSE = best
    trial.set_user_attr("best_round", best_round)

    return float(cv["test-rmse-mean"].min())

# ---------------------------------------------------------------- baseline
def _base_params(task: str) -> dict:
    p = {'max_depth': 3, 'eta': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8,
         'min_child_weight': 3, 'lambda': 1.0, 'seed': SEED, 'nthread': 1}
    if task == 'classification':
        p.update(objective='binary:logistic', eval_metric='auc')
    else:
        p.update(objective='reg:squarederror', eval_metric='rmse')
    return p


def _fit_baseline(prep: dict, task: str, max_rounds: int = 1000):
    params = _base_params(task)
    cv = xgb.cv(params, prep['dtrain'], num_boost_round=max_rounds, nfold=N_FOLDS,
                stratified=(task == 'classification'), early_stopping_rounds=30,
                seed=SEED)
    metric = params['eval_metric']
    col = f'test-{metric}-mean'
    best_round = int(cv[col].idxmax() if task == 'classification' else cv[col].idxmin()) + 1
    model = xgb.train(params, prep['dtrain'], num_boost_round=best_round)
    return model, params, best_round, float(cv[col].iloc[best_round - 1])


def _importances(model, features) -> pd.Series:
    s = pd.Series(model.get_score(importance_type='gain')).reindex(features).fillna(0.0)
    return (s / s.sum()).sort_values(ascending=False)


def run_classification(df: pd.DataFrame, select: bool = True, top_k=None) -> dict:
    """Phase 1 baseline: fire (area > 0) vs. no fire."""
    prep = prepare(df, 'classification', select, top_k)
    dtrain = prep['dtrain']
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(n_startup_trials=25, seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(lambda trial: objective_clf(trial, dtrain, 1000, 'classification'), n_trials=80)

    rounds = study.best_trial.user_attrs["best_round"]
    cv_auc = study.best_value

    params = {
        **study.best_params,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "seed": SEED,
    }
    model = xgb.train(
        params=params, dtrain=dtrain, num_boost_round=rounds
    )
    # model, params, rounds, cv_auc = _fit_baseline(prep, 'classification')
    proba = model.predict(prep['dtest'])
    y_te = prep['y_test']
    return {'model': model, 'params': params, 'n_rounds': rounds,
            'features': prep['features'], 'cv_auc': cv_auc,
            'test_auc': roc_auc_score(y_te, proba),
            'test_accuracy': accuracy_score(y_te, proba >= 0.5),
            'test_f1': f1_score(y_te, proba >= 0.5),
            'importances': _importances(model, prep['features']),
            'y_test': y_te, 'proba_test': proba, 'prep': prep, 'study': study}


def run_regression(df: pd.DataFrame, select: bool = True, top_k=None) -> dict:
    """Phase 2 baseline: ln(area + 1) given a fire occurred."""
    prep = prepare(df, 'regression', select, top_k)
    dtrain = prep['dtrain']
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(n_startup_trials=25, seed=SEED)
    study = optuna.create_study(direction="minimize", sampler=sampler)  # minimise RMSE
    study.optimize(lambda trial: objective_reg(trial, dtrain, 1000, 'regression'), n_trials=80)

    rounds = study.best_trial.user_attrs["best_round"]
    cv_rmse = study.best_value
    params = {
            **study.best_params,
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "seed": SEED,
        }
    model = xgb.train(
            params=params, dtrain=dtrain, num_boost_round=rounds
        )
    #model, params, rounds, cv_rmse = _fit_baseline(prep, 'regression')
    pred = model.predict(prep['dtest'])
    y_te = prep['y_test']
    return {'model': model, 'params': params, 'n_rounds': rounds,
            'features': prep['features'], 'cv_rmse': cv_rmse,
            'test_rmse': float(np.sqrt(mean_squared_error(y_te, pred))),
            'test_mae': mean_absolute_error(y_te, pred),
            'test_r2': r2_score(y_te, pred),
            'importances': _importances(model, prep['features']),
            'y_test': y_te, 'pred_test': pred, 'prep': prep, 'study': study}

def scalar_metrics(res: dict) -> dict:
    """Drop the model object and importances so the rest is JSON-safe."""
    return {k: v for k, v in res.items() if k not in ("model", "importances", "y_test", "pred_test", "proba_test", "prep", "study")}


def main(csv_path: str | None = None) -> None:
    df = load_data(csv_path)
    clf, reg = run_classification(df), run_regression(df)
    out = {"classification": scalar_metrics(clf), "regression": scalar_metrics(reg)}
    print(json.dumps(out, indent=2, default=float))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "xgboost_metrics.json").write_text(
        json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)