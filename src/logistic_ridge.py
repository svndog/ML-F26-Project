"""Logistic / ridge regression baselines for the dual-phase wildfire project (STAT 6655).

Phase 1: L2-penalised logistic regression, burned area >= 100 m² (1) vs. < 100 m² (0).
Every row of the data is a fire; area 0 means it burned less than 100 m² (Cortez and Morais, 2007).
Phase 2: ridge regression on ln(area + 1), fire rows only.

Penalty notation (use the same in the report and every figure)
-------------------------------------------------------------
lambda (λ) is the L2 penalty weight for BOTH models: larger λ = more shrinkage.
  * Ridge:    minimise  sum (y - Xb)^2 + λ ||b||^2          (scikit-learn `alpha` = λ)
  * Logistic: minimise  sum log-loss  + (λ / 2) ||b||^2     (scikit-learn `C` = 1 / λ)
λ -> 0 gives the unpenalised model; λ -> infinity shrinks every slope to 0
(the intercept-only / mean-only model).

Tuning
------
  * Logistic: λ chosen by 5-fold CV log loss (a proper scoring rule that
    rewards calibrated probabilities). CV AUC is also recorded. AUC alone is a
    poor tuning target here: it depends only on the ranking of predictions,
    and the ranking stops changing as λ grows, so AUC plateaus instead of
    returning to 0.5.
  * Ridge: λ chosen by 5-fold CV root mean squared error (RMSE).
  * The decision threshold is chosen on out-of-fold training probabilities
    (Youden's J), never on the test set.

Notebook:
    from src.logistic_ridge import run_classification, run_regression, make_figures
CLI (from repo root):
    python -m src.logistic_ridge [optional/path/to/forest_fires.csv]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import PROJECT_ROOT, RESULTS_DIR, SEED, TEST_SIZE, get_features, load_data
from src.evaluation import (PHASE1, PHASE2, evaluate_classifier,
                            evaluate_regressor, phase1_cv, phase2_cv,
                            plot_pred_vs_true, plot_probability_hist,
                            plot_roc_cv_test, repeated_cv)

CATEGORICAL = ["month", "day"]
LAMBDAS_LOGISTIC = np.logspace(-4, 6, 21)   # 21 candidate models, 5 folds each
LAMBDAS_RIDGE = np.logspace(-4, 8, 25)      # 25 candidate models, 5 folds each
FIGURES = PROJECT_ROOT / "notebooks" / "figures"


def _preprocessor(features: list[str]) -> ColumnTransformer:
    numeric = [c for c in features if c not in CATEGORICAL]
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])


def _coefficients(pipe: Pipeline, coef: np.ndarray) -> pd.Series:
    names = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    s = pd.Series(np.ravel(coef), index=names)
    return s.reindex(s.abs().sort_values(ascending=False).index)


def _split_phase1(df):
    feats = get_features(df)
    return train_test_split(df[feats], df["fire"], test_size=TEST_SIZE,
                            stratify=df["fire"], random_state=SEED)


def _split_phase2(df):
    fires = df[df["fire"] == 1]
    feats = get_features(fires)
    return train_test_split(fires[feats], fires["log_area"], test_size=TEST_SIZE,
                            random_state=SEED)


# --------------------------------------------------------------------------
# Phase 1
# --------------------------------------------------------------------------
def run_classification(df: pd.DataFrame, lambdas=LAMBDAS_LOGISTIC) -> dict:
    X_tr, X_te, y_tr, y_te = _split_phase1(df)
    pipe = Pipeline([("prep", _preprocessor(list(X_tr.columns))),
                     ("clf", LogisticRegression(max_iter=10000))])
    search = GridSearchCV(
        pipe, {"clf__C": 1 / np.asarray(lambdas)}, cv=phase1_cv(), n_jobs=-1,
        scoring={"log_loss": "neg_log_loss", "auc": "roc_auc",
                 "balanced_accuracy": "balanced_accuracy"},
        refit="log_loss").fit(X_tr, y_tr)

    cvr = pd.DataFrame(search.cv_results_)
    tuning = pd.DataFrame({
        "lambda": 1 / cvr["param_clf__C"].astype(float),
        "cv_log_loss": -cvr["mean_test_log_loss"], "cv_log_loss_sd": cvr["std_test_log_loss"],
        "cv_auc": cvr["mean_test_auc"], "cv_auc_sd": cvr["std_test_auc"],
        "cv_balanced_accuracy_at_0.5": cvr["mean_test_balanced_accuracy"],
    }).sort_values("lambda").reset_index(drop=True)
    p = y_tr.mean()
    null_log_loss = float(-(p * np.log(p) + (1 - p) * np.log(1 - p)))

    best = search.best_estimator_
    ev = evaluate_classifier(best, X_tr, y_tr, X_te, y_te)
    lam = float(1 / search.best_params_["clf__C"])
    rep = repeated_cv(best, pd.concat([X_tr, X_te]), pd.concat([y_tr, y_te]),
                      "roc_auc", classification=True)
    return {
        "model": ev["model"], "search": search, "eval": ev, "tuning": tuning,
        "best_lambda": lam, "null_cv_log_loss": null_log_loss,
        "lambda_at_grid_edge": lam in (min(lambdas), max(lambdas)),
        "repeated_cv_auc_mean": float(rep.mean()), "repeated_cv_auc_sd": float(rep.std()),
        "coefficients": _coefficients(ev["model"], ev["model"].named_steps["clf"].coef_),
        "X_train": X_tr, "y_train": y_tr,
    }


# --------------------------------------------------------------------------
# Phase 2
# --------------------------------------------------------------------------
def run_regression(df: pd.DataFrame, lambdas=LAMBDAS_RIDGE) -> dict:
    X_tr, X_te, y_tr, y_te = _split_phase2(df)
    pipe = Pipeline([("prep", _preprocessor(list(X_tr.columns))), ("reg", Ridge())])
    search = GridSearchCV(pipe, {"reg__alpha": np.asarray(lambdas)}, cv=phase2_cv(),
                          scoring="neg_root_mean_squared_error", n_jobs=-1).fit(X_tr, y_tr)
    cvr = pd.DataFrame(search.cv_results_)
    tuning = pd.DataFrame({
        "lambda": cvr["param_reg__alpha"].astype(float),
        "cv_rmse": -cvr["mean_test_score"], "cv_rmse_sd": cvr["std_test_score"],
    }).sort_values("lambda").reset_index(drop=True)

    best = search.best_estimator_
    ev = evaluate_regressor(best, X_tr, y_tr, X_te, y_te)
    # Unpenalised comparison (smallest λ on the grid ~ ordinary least squares)
    ols = Pipeline([("prep", _preprocessor(list(X_tr.columns))),
                    ("reg", Ridge(alpha=float(min(lambdas))))])
    ev_ols = evaluate_regressor(ols, X_tr, y_tr, X_te, y_te)
    lam = float(search.best_params_["reg__alpha"])
    return {
        "model": ev["model"], "search": search, "eval": ev, "eval_unpenalised": ev_ols,
        "tuning": tuning, "best_lambda": lam,
        "lambda_at_grid_edge": lam in (min(lambdas), max(lambdas)),
        "mean_only_cv_rmse": ev["cv"]["mean_only_rmse"],
        "coefficients": _coefficients(ev["model"], ev["model"].named_steps["reg"].coef_),
    }


# --------------------------------------------------------------------------
# Why is there so little linear signal? Univariate associations.
# --------------------------------------------------------------------------
def univariate_associations(df: pd.DataFrame) -> pd.DataFrame:
    """Correlation of each predictor with fire (point-biserial) and with
    ln(area + 1) among fires (Pearson), with 95% confidence intervals."""
    fires = df[df["fire"] == 1]
    rows = []
    for c in get_features(df):
        for target, d, y in [("fire", df, df["fire"]), ("ln(area + 1)", fires, fires["log_area"])]:
            r = stats.pearsonr(d[c], y)
            ci = r.confidence_interval(0.95)
            rows.append({"feature": c, "target": target, "r": r.statistic,
                         "ci_low": ci.low, "ci_high": ci.high, "p_value": r.pvalue, "n": len(d)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures (titles are written to be read without the caption)
# --------------------------------------------------------------------------
def plot_logistic_tuning(res: dict, axes=None):
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    t, lam = res["tuning"], res["best_lambda"]
    axes[0].errorbar(t["lambda"], t["cv_log_loss"], yerr=t["cv_log_loss_sd"], marker="o",
                     capsize=3, label="CV mean ± 1 SD (5 folds)")
    axes[0].axhline(res["null_cv_log_loss"], c="tab:red", ls=":",
                    label=f"Intercept-only model = {res['null_cv_log_loss']:.4f}")
    axes[0].set(ylabel="CV log loss (lower is better)",
                title=f"Logistic regression, {PHASE1}:\nCV log loss across penalty λ (used for selection)")
    axes[1].errorbar(t["lambda"], t["cv_auc"], yerr=t["cv_auc_sd"], marker="o", capsize=3,
                     label="CV mean ± 1 SD (5 folds)")
    axes[1].axhline(0.5, c="tab:red", ls=":", label="No skill (AUC = 0.5)")
    axes[1].set(ylabel="CV AUC (higher is better)",
                title=f"Logistic regression, {PHASE1}:\nCV AUC across penalty λ (not used for selection)")
    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(lam, c="tab:green", ls="--", label=f"Selected λ = {lam:.3g}")
        ax.set_xlabel("Penalty λ (log scale; larger = more shrinkage)")
        ax.legend(fontsize=8)
    return axes


def plot_ridge_tuning(res: dict, ax=None):
    ax = ax or plt.subplots(figsize=(6.5, 4.2))[1]
    t, lam = res["tuning"], res["best_lambda"]
    ax.errorbar(t["lambda"], t["cv_rmse"], yerr=t["cv_rmse_sd"], marker="o", capsize=3,
                label="CV mean ± 1 SD (5 folds)")
    ax.axhline(res["mean_only_cv_rmse"], c="tab:red", ls=":",
               label=f"Mean-only model = {res['mean_only_cv_rmse']:.3f}")
    ax.axvline(lam, c="tab:green", ls="--", label=f"Selected λ = {lam:.3g}")
    ax.set_xscale("log")
    ax.set(xlabel="Penalty λ (log scale; larger = more shrinkage)",
           ylabel="CV RMSE of ln(area + 1) (lower is better)",
           title=f"Ridge regression, {PHASE2}:\nCV RMSE across penalty λ")
    ax.legend(fontsize=8)
    return ax


def plot_univariate(assoc: pd.DataFrame, axes=None):
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, target, title in [(axes[0], "fire", "burned area ≥ 100 m² (yes/no), all fires"),
                              (axes[1], "ln(area + 1)", "ln(area + 1), fires that burned ≥ 100 m²")]:
        a = assoc[assoc["target"] == target].reset_index(drop=True)
        ax.errorbar(a["r"], range(len(a)), xerr=[a["r"] - a["ci_low"], a["ci_high"] - a["r"]],
                    fmt="o", capsize=3)
        ax.axvline(0, c="grey", lw=1)
        ax.set_yticks(range(len(a)), a["feature"])
        ax.set(xlabel="Pearson correlation r with 95% confidence interval\n(month and day as calendar codes 1-12 and 1-7)", xlim=(-0.35, 0.35),
               title=f"Univariate correlation of each predictor with\n{title}, n = {a['n'][0]}")
    return axes


def make_figures(cls: dict, reg: dict, assoc: pd.DataFrame, figdir: Path = FIGURES) -> list[Path]:
    figdir.mkdir(parents=True, exist_ok=True)
    out = []

    def save(fig, name):
        fig.tight_layout()
        p = figdir / name
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        out.append(p)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2)); plot_logistic_tuning(cls, axes)
    save(fig, "logistic_tuning.png")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    plot_roc_cv_test(cls["eval"], "Logistic regression", axes[0])
    plot_probability_hist(cls["eval"], "Logistic regression", axes[1])
    save(fig, "logistic_roc_probabilities.png")
    fig, ax = plt.subplots(figsize=(6.5, 4.2)); plot_ridge_tuning(reg, ax)
    save(fig, "ridge_tuning.png")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True)
    plot_pred_vs_true(reg["eval"], f"Ridge regression (selected λ = {reg['best_lambda']:.3g})", axes)
    save(fig, "ridge_pred_vs_true.png")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True)
    plot_pred_vs_true(reg["eval_unpenalised"], "Unpenalised linear regression (λ = 0.0001)", axes)
    save(fig, "ridge_unpenalised_pred_vs_true.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True); plot_univariate(assoc, axes)
    save(fig, "univariate_correlations.png")
    return out


def summary(cls: dict, reg: dict) -> dict:
    ce, re = cls["eval"], reg["eval"]
    strip = lambda d: {k: v for k, v in d.items()}
    return {
        "classification": {
            "best_lambda": cls["best_lambda"], "lambda_at_grid_edge": cls["lambda_at_grid_edge"],
            "lambda_grid": [float(LAMBDAS_LOGISTIC.min()), float(LAMBDAS_LOGISTIC.max()),
                            len(LAMBDAS_LOGISTIC)],
            "null_cv_log_loss": cls["null_cv_log_loss"],
            "repeated_cv_auc_mean": cls["repeated_cv_auc_mean"],
            "repeated_cv_auc_sd": cls["repeated_cv_auc_sd"],
            "majority_class_test_accuracy": ce["majority_class_test_accuracy"],
            "cv": strip(ce["cv"]), "test": strip(ce["test"]), "test_at_0.5": strip(ce["test_at_0.5"]),
        },
        "regression": {
            "best_lambda": reg["best_lambda"], "lambda_at_grid_edge": reg["lambda_at_grid_edge"],
            "lambda_grid": [float(LAMBDAS_RIDGE.min()), float(LAMBDAS_RIDGE.max()), len(LAMBDAS_RIDGE)],
            "train": re["train"], "cv": re["cv"], "test": re["test"],
            "unpenalised": {"train": reg["eval_unpenalised"]["train"],
                            "cv": reg["eval_unpenalised"]["cv"],
                            "test": reg["eval_unpenalised"]["test"]},
        },
    }


def main(csv_path: str | None = None) -> None:
    df = load_data(csv_path)
    cls, reg = run_classification(df), run_regression(df)
    assoc = univariate_associations(df)
    out = summary(cls, reg)
    print(json.dumps(out, indent=2, default=float))
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "logistic_ridge_metrics.json").write_text(json.dumps(out, indent=2, default=float))
    for p in make_figures(cls, reg, assoc):
        print("saved", p)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
