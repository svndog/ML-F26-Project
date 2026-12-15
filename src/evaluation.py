"""Shared evaluation and plotting tools for every model (STAT 6655 wildfire project).

Model-agnostic: works with any scikit-learn style estimator, including
GridSearchCV objects wrapping RandomForest, SVC, LogisticRegression, Ridge,
XGBClassifier and XGBRegressor.

Typical use for a Phase 1 classifier (e.g. XGBoost):

    from src.evaluation import evaluate_classifier, plot_roc_cv_test
    res = evaluate_classifier(search.best_estimator_, X_tr, y_tr, X_te, y_te)
    plot_roc_cv_test(res, "XGBoost")

Typical use for a Phase 2 regressor:

    from src.evaluation import evaluate_regressor, plot_pred_vs_true
    res = evaluate_regressor(search.best_estimator_, X_tr, y_tr, X_te, y_te)
    plot_pred_vs_true(res, "XGBoost")

Terminology used in every plot and table (define these in the report):
    AUC   area under the receiver operating characteristic (ROC) curve
    RMSE  root mean squared error, on the ln(area + 1) scale
    MAE   mean absolute error, on the ln(area + 1) scale
    CV    cross-validation (5-fold, shared folds from src/data.py)
    OOF   out-of-fold: each training point predicted by the fold model that did not see it
    SHAP  SHapley Additive exPlanations
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, log_loss, mean_absolute_error,
                             mean_squared_error, roc_auc_score, roc_curve)
from sklearn.model_selection import (KFold, RepeatedKFold,
                                     RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score)

from src.data import N_FOLDS, SEED

PHASE1 = "Phase 1 (did the fire burn ≥ 100 m²?)"
PHASE2 = "Phase 2 (burned area, ln(area + 1))"


# --------------------------------------------------------------------------
# Folds
# --------------------------------------------------------------------------
def phase1_cv() -> StratifiedKFold:
    return StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)


def phase2_cv() -> KFold:
    return KFold(N_FOLDS, shuffle=True, random_state=SEED)


# --------------------------------------------------------------------------
# Phase 1: classification
# --------------------------------------------------------------------------
def youden_threshold(y, proba) -> float:
    """Threshold that maximises sensitivity + specificity - 1 (= balanced accuracy)."""
    fpr, tpr, thr = roc_curve(y, proba)
    return float(thr[np.argmax(tpr - fpr)])


def classification_metrics(y, proba, threshold: float = 0.5) -> dict:
    """AUC, log loss, and threshold-based metrics. Balanced accuracy replaces F1."""
    y = np.asarray(y)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "auc": roc_auc_score(y, proba),
        "log_loss": log_loss(y, np.clip(proba, 1e-15, 1 - 1e-15)),
        "brier": brier_score_loss(y, proba),   # mean squared error of the probabilities
        "threshold": threshold,
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "n_predicted_fire": int(pred.sum()),
        "n": int(len(y)),
    }


def evaluate_classifier(estimator, X_tr, y_tr, X_te, y_te, cv=None,
                        tune_threshold: bool = True) -> dict:
    """Out-of-fold (CV) and test evaluation for a Phase 1 classifier.

    ``estimator`` should already carry the chosen hyperparameters (e.g.
    ``search.best_estimator_``). It is refit inside each CV fold to get honest
    out-of-fold probabilities, then refit on all training data for the test set.

    If ``tune_threshold`` is True, the decision threshold is chosen on the
    out-of-fold training probabilities (Youden's J), never on the test set.
    """
    cv = cv or phase1_cv()
    p_oof = cross_val_predict(clone(estimator), X_tr, y_tr, cv=cv,
                              method="predict_proba")[:, 1]
    model = clone(estimator).fit(X_tr, y_tr)
    p_te = model.predict_proba(X_te)[:, 1]
    thr = youden_threshold(y_tr, p_oof) if tune_threshold else 0.5
    return {
        "model": model,
        "threshold": thr,
        "cv": classification_metrics(y_tr, p_oof, thr),
        "test": classification_metrics(y_te, p_te, thr),
        "test_at_0.5": classification_metrics(y_te, p_te, 0.5),
        "majority_class_test_accuracy": float(max(np.mean(y_te), 1 - np.mean(y_te))),
        "y_cv": np.asarray(y_tr), "p_cv": p_oof,
        "y_test": np.asarray(y_te), "p_test": p_te,
    }


def plot_roc_cv_test(res: dict, model_name: str, ax=None):
    """ROC curves for out-of-fold CV predictions and the test set on one canvas."""
    ax = ax or plt.subplots(figsize=(5, 5))[1]
    for key, ys, ps, style in [("CV (out-of-fold, training set)", "y_cv", "p_cv", "-"),
                               ("Test set", "y_test", "p_test", "--")]:
        fpr, tpr, _ = roc_curve(res[ys], res[ps])
        auc = roc_auc_score(res[ys], res[ps])
        ax.plot(fpr, tpr, style, lw=2, label=f"{key}: AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], ":", c="grey", label="No skill (AUC = 0.5)")
    ax.set(xlabel="False positive rate (1 - specificity)",
           ylabel="True positive rate (sensitivity)",
           title=f"{model_name}, {PHASE1}:\nROC curves, CV vs. test", xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
    return ax


def plot_probability_hist(res: dict, model_name: str, ax=None):
    """Distribution of predicted fire probabilities by true class (test set).

    Reveals when a model predicts nearly the same probability for every case.
    """
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    p, y = res["p_test"], res["y_test"]
    bins = np.linspace(0, 1, 41)
    ax.hist(p[y == 0], bins=bins, alpha=0.6, label="True class: burned < 100 m²")
    ax.hist(p[y == 1], bins=bins, alpha=0.6, label="True class: burned ≥ 100 m²")
    ax.axvline(res["threshold"], c="k", ls="--",
               label=f"Decision threshold = {res['threshold']:.3f}")
    ax.set(xlabel="Predicted probability of burning ≥ 100 m²", ylabel="Number of test observations",
           title=f"{model_name}, {PHASE1}:\npredicted probabilities on the test set")
    ax.legend(fontsize=8)
    return ax


# --------------------------------------------------------------------------
# Phase 2: regression
# --------------------------------------------------------------------------
def regression_metrics(y, pred, mean_only_value: float) -> dict:
    """RMSE and MAE, plus the same metrics for a mean-only (null) model.

    ``skill`` = 1 - RMSE / RMSE_mean_only: > 0 beats the null model, < 0 is worse.
    R-squared is deliberately not reported.
    """
    y, pred = np.asarray(y), np.asarray(pred)
    rmse = float(np.sqrt(mean_squared_error(y, pred)))
    rmse0 = float(np.sqrt(np.mean((y - mean_only_value) ** 2)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y, pred)),
        "mean_only_rmse": rmse0,
        "mean_only_mae": float(np.mean(np.abs(y - mean_only_value))),
        "skill_vs_mean_only": 1 - rmse / rmse0,
        "pred_sd": float(np.std(pred)),
        "n": int(len(y)),
    }


def evaluate_regressor(estimator, X_tr, y_tr, X_te, y_te, cv=None) -> dict:
    """Training (resubstitution), out-of-fold CV and test evaluation for Phase 2."""
    cv = cv or phase2_cv()
    pred_oof = cross_val_predict(clone(estimator), X_tr, y_tr, cv=cv)
    model = clone(estimator).fit(X_tr, y_tr)
    pred_tr, pred_te = model.predict(X_tr), model.predict(X_te)
    ybar = float(np.mean(y_tr))
    return {
        "model": model,
        "train": regression_metrics(y_tr, pred_tr, ybar),
        "cv": regression_metrics(y_tr, pred_oof, ybar),
        "test": regression_metrics(y_te, pred_te, ybar),
        "sets": {
            "Training (resubstitution)": (np.asarray(y_tr), pred_tr),
            "CV (out-of-fold)": (np.asarray(y_tr), pred_oof),
            "Test": (np.asarray(y_te), pred_te),
        },
        "mean_only_value": ybar,
    }


def plot_pred_vs_true(res: dict, model_name: str, axes=None):
    """Predicted vs. observed ln(area + 1) for training, CV and test data."""
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(14, 4.6), sharex=True, sharey=True)
    allv = np.concatenate([np.concatenate(v) for v in res["sets"].values()])
    lim = (min(0, allv.min()) - 0.2, allv.max() + 0.2)
    keymap = {"Training (resubstitution)": "train", "CV (out-of-fold)": "cv", "Test": "test"}
    for ax, (name, (y, p)) in zip(axes, res["sets"].items()):
        m = res[keymap[name]]
        ax.scatter(y, p, s=18, alpha=0.6)
        ax.plot(lim, lim, "k--", lw=1, label="Perfect prediction (y = x)")
        ax.axhline(res["mean_only_value"], c="tab:red", lw=1,
                   label=f"Mean-only prediction = {res['mean_only_value']:.2f}")
        ax.set(xlim=lim, ylim=lim, xlabel="Observed ln(area + 1)",
               title=f"{name}, n = {m['n']}\nRMSE = {m['rmse']:.3f} "
                     f"(mean-only {m['mean_only_rmse']:.3f})")
        ax.set_aspect("equal")
    axes[0].set_ylabel("Predicted ln(area + 1)")
    axes[0].legend(fontsize=8, loc="upper left")
    plt.suptitle(f"{model_name}, {PHASE2}: predicted vs. observed burn size", y=1.02)
    return axes


# --------------------------------------------------------------------------
# Hyperparameter tuning plots
# --------------------------------------------------------------------------
def _cv_table(search, score_sign: float = 1.0) -> pd.DataFrame:
    cvr = pd.DataFrame(search.cv_results_)
    cvr["score"] = score_sign * cvr["mean_test_score"]
    return cvr


def plot_tuning_curve(search, param: str, score_label: str, model_name: str,
                      phase: str, score_sign: float = 1.0, param_label: str | None = None,
                      log_x: bool = True, ax=None, baseline: float | None = None,
                      baseline_label: str = "Baseline"):
    """1-D CV score vs. one hyperparameter, with +/- 1 SD across folds."""
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    cvr = _cv_table(search, score_sign).sort_values(f"param_{param}")
    x = cvr[f"param_{param}"].astype(float)
    ax.errorbar(x, cvr["score"], yerr=cvr["std_test_score"], marker="o", capsize=3,
                label="CV mean ± 1 SD across 5 folds")
    best = search.best_params_[param]
    ax.axvline(best, c="tab:green", ls="--", label=f"Selected: {param_label or param} = {best:.3g}")
    if baseline is not None:
        ax.axhline(baseline, c="tab:red", ls=":", label=baseline_label)
    if log_x:
        ax.set_xscale("log")
    ax.set(xlabel=param_label or param, ylabel=score_label,
           title=f"{model_name}, {phase}:\nCV {score_label} across {param_label or param}")
    ax.legend(fontsize=8)
    return ax


def plot_tuning_heatmap(search, param_x: str, param_y: str, score_label: str,
                        model_name: str, phase: str, score_sign: float = 1.0,
                        higher_is_better: bool = True, ax=None):
    """2-D heatmap of CV score over two hyperparameters.

    If the grid has more than two hyperparameters, each cell shows the best CV
    score over the others (stated in the title).
    """
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    cvr = _cv_table(search, score_sign)
    agg = "max" if higher_is_better else "min"
    def _key(v):  # numeric order, with None ("no limit") placed last
        try:
            return (0, float(v))
        except (TypeError, ValueError):
            return (1, str(v))
    for p in (param_x, param_y):
        cvr[f"param_{p}"] = cvr[f"param_{p}"].map(lambda v: "None" if v is None else v).astype(object)
    tab = cvr.pivot_table(index=f"param_{param_y}", columns=f"param_{param_x}",
                          values="score", aggfunc=agg)
    tab = tab.loc[sorted(tab.index, key=_key, reverse=True), sorted(tab.columns, key=_key)]
    cmap = "viridis" if higher_is_better else "viridis_r"
    im = ax.imshow(tab.values, cmap=cmap, aspect="auto")
    fmt = lambda v: f"{v:.3g}" if isinstance(v, float) else str(v)
    ax.set_xticks(range(tab.shape[1]), [fmt(v) for v in tab.columns], rotation=45)
    ax.set_yticks(range(tab.shape[0]), [fmt(v) for v in tab.index])
    vals = tab.values
    lo, hi = np.nanmin(vals), np.nanmax(vals)
    best_ij = np.unravel_index(np.nanargmax(vals) if higher_is_better else np.nanargmin(vals),
                               vals.shape)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = vals[i, j]
            if np.isfinite(v):
                # viridis is light at its top end: dark text there, white text elsewhere
                frac = (v - lo) / (hi - lo) if hi > lo else 0.5
                light = frac > 0.6 if higher_is_better else frac < 0.4
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                        color="black" if light else "white",
                        fontweight="bold" if (i, j) == best_ij else "normal")
    ax.add_patch(plt.Rectangle((best_ij[1] - 0.5, best_ij[0] - 0.5), 1, 1, fill=False,
                               ec="red", lw=2.5, label="Best CV score"))
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8, frameon=False)
    others = [c[6:] for c in cvr.columns if c.startswith("param_")
              and c not in (f"param_{param_x}", f"param_{param_y}")]
    note = f"\n(best over {', '.join(others)})" if others else ""
    ax.set(xlabel=param_x, ylabel=param_y,
           title=f"{model_name}, {phase}:\nCV {score_label}{note}")
    plt.colorbar(im, ax=ax, label=f"CV {score_label}")
    return ax


# --------------------------------------------------------------------------
# Robustness: repeated CV
# --------------------------------------------------------------------------
def repeated_cv(estimator, X, y, scoring: str, classification: bool,
                n_repeats: int = 10) -> pd.Series:
    """Scores from repeated 5-fold CV (different shuffles), to show their spread."""
    splitter = (RepeatedStratifiedKFold if classification else RepeatedKFold)(
        n_splits=N_FOLDS, n_repeats=n_repeats, random_state=SEED)
    s = cross_val_score(clone(estimator), X, y, cv=splitter, scoring=scoring, n_jobs=-1)
    return pd.Series(s, name=scoring)


# --------------------------------------------------------------------------
# SHAP (tree models: random forest, XGBoost)
# --------------------------------------------------------------------------
def shap_values(model, X: pd.DataFrame, classification: bool) -> pd.DataFrame:
    """SHAP values for a fitted tree model, one column per feature.

    Uses the ``shap`` package if installed. For XGBoost models it falls back to
    XGBoost's built-in TreeSHAP (``pred_contribs=True``), which needs no extra
    package. For classifiers the values are on the log-odds scale.
    """
    try:
        import shap
        sv = shap.TreeExplainer(model).shap_values(X)
        if isinstance(sv, list):                 # older shap, sklearn classifier
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                         # newer shap, (n, features, classes)
            sv = sv[:, :, 1]
    except ImportError:
        import xgboost as xgb
        booster = model.get_booster()
        sv = booster.predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
    return pd.DataFrame(sv, columns=X.columns, index=X.index)


def plot_shap(sv: pd.DataFrame, X: pd.DataFrame, model_name: str, phase: str,
              classification: bool, axes=None):
    """Left: mean |SHAP| importance. Right: per-observation SHAP values
    coloured by the feature's value (a beeswarm-style summary)."""
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(13, 4.8),
                               gridspec_kw={"width_ratios": [1, 1.5]})
    unit = "log-odds of burning ≥ 100 m²" if classification else "ln(area + 1)"
    order = sv.abs().mean().sort_values().index
    sv.abs().mean()[order].plot.barh(ax=axes[0])
    axes[0].set(xlabel=f"Mean |SHAP value| ({unit})",
                title=f"{model_name}, {phase}:\nglobal feature importance (SHAP)")
    rng = np.random.default_rng(SEED)
    for i, f in enumerate(order):
        v = X[f].to_numpy(dtype=float)
        col = (v - np.nanmin(v)) / (np.ptp(v) or 1)
        axes[1].scatter(sv[f], i + rng.uniform(-0.25, 0.25, len(v)), c=col,
                        cmap="coolwarm", s=10, alpha=0.7)
    axes[1].axvline(0, c="grey", lw=1)
    axes[1].set_yticks(range(len(order)), order)
    axes[1].set(xlabel=f"SHAP value (effect on {unit})",
                title="Effect of each observation's feature value\n"
                      "(red = high feature value, blue = low)")
    return axes


# --------------------------------------------------------------------------
# Comparison table across models
# --------------------------------------------------------------------------
def comparison_row(model_name: str, res: dict, phase: int) -> dict:
    if phase == 1:
        return {"Model": model_name,
                "CV AUC": res["cv"]["auc"], "Test AUC": res["test"]["auc"],
                "Test balanced accuracy": res["test"]["balanced_accuracy"],
                "Test sensitivity": res["test"]["sensitivity"],
                "Test specificity": res["test"]["specificity"],
                "Test Brier score": res["test"]["brier"],
                "Threshold": res["threshold"]}
    return {"Model": model_name,
            "CV RMSE": res["cv"]["rmse"], "Test RMSE": res["test"]["rmse"],
            "Test MAE": res["test"]["mae"],
            "Test skill vs. mean-only": res["test"]["skill_vs_mean_only"]}


# --------------------------------------------------------------------------
# Adapters and multi-model plots
# --------------------------------------------------------------------------
def xgb_sklearn(res: dict, task: str):
    """Rebuild the tuned XGBoost booster from src/xgb_model.py as a scikit-learn
    estimator (same parameters and number of rounds), so it can go through
    evaluate_classifier / evaluate_regressor with the shared CV folds."""
    from xgboost import XGBClassifier, XGBRegressor
    p = {k: v for k, v in res["params"].items() if k not in ("objective", "eval_metric", "seed")}
    est = XGBClassifier if task == "classification" else XGBRegressor
    return est(n_estimators=int(res["n_rounds"]), random_state=res["params"].get("seed", SEED),
               objective=res["params"]["objective"], **p)


def search_table(search=None, study=None, param_names: dict | None = None) -> pd.DataFrame:
    """One row per tried setting, with a 'score' column (higher = better for
    AUC, lower = better for RMSE). Works for GridSearchCV/RandomizedSearchCV
    (``search``) and Optuna (``study``). ``param_names`` renames parameters."""
    if study is not None:
        t = study.trials_dataframe()
        t = t[t["state"] == "COMPLETE"].rename(columns={"value": "score"})
        t.columns = [c[7:] if c.startswith("params_") else c for c in t.columns]
    else:
        t = pd.DataFrame(search.cv_results_)
        t["score"] = t["mean_test_score"]
        if t["score"].lt(0).all():               # neg_root_mean_squared_error
            t["score"] = -t["score"]
        t.columns = [c.split("__")[-1] if c.startswith("param_") else c for c in t.columns]
        t.columns = [c[6:] if c.startswith("param_") else c for c in t.columns]
    return t.rename(columns=param_names or {})


def plot_search_2d(table: pd.DataFrame, x: str, y: str, score_label: str,
                   model_name: str, phase: str, higher_is_better: bool = True,
                   log_x: bool = False, log_y: bool = False, ax=None):
    """Every tried setting as a point on two hyperparameters, coloured by CV
    score. The 2-D view for random or Bayesian (Optuna) searches, where the
    settings do not form a grid."""
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    t = table.copy()
    for c in (x, y):
        t[c] = pd.to_numeric(t[c].replace({None: np.nan}), errors="coerce")
    t = t.dropna(subset=[x, y, "score"]).sort_values("score", ascending=higher_is_better)
    sc = ax.scatter(t[x], t[y], c=t["score"], cmap="viridis" if higher_is_better else "viridis_r",
                    s=45, edgecolor="k", lw=0.3)
    b = t.iloc[-1]
    ax.scatter(b[x], b[y], marker="*", s=350, c="red", edgecolor="k",
               label=f"Best: {x} = {b[x]:.3g}, {y} = {b[y]:.3g}")
    if log_x: ax.set_xscale("log")
    if log_y: ax.set_yscale("log")
    ax.set(xlabel=x, ylabel=y, title=f"{model_name}, {phase}:\nCV {score_label} for each of "
                                     f"{len(t)} settings tried")
    plt.colorbar(sc, ax=ax, label=f"CV {score_label}")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.15), frameon=False)
    return ax


def plot_roc_models(results: dict, which: str = "test", ax=None):
    """ROC curves of several Phase 1 models on one canvas.
    ``results`` maps model name -> evaluate_classifier() output.
    ``which`` is 'test' or 'cv' (out-of-fold training predictions)."""
    ax = ax or plt.subplots(figsize=(5.5, 5.5))[1]
    ys, ps = ("y_test", "p_test") if which == "test" else ("y_cv", "p_cv")
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(r[ys], r[ps])
        ax.plot(fpr, tpr, lw=2, label=f"{name}: AUC = {roc_auc_score(r[ys], r[ps]):.3f}")
    ax.plot([0, 1], [0, 1], ":", c="grey", label="No skill (AUC = 0.5)")
    label = "test set (n = 104)" if which == "test" else "CV, out-of-fold training predictions (n = 413)"
    ax.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
           title=f"All models, {PHASE1}:\nROC curves, {label}", xlim=(0, 1), ylim=(0, 1))
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
    return ax


# --------------------------------------------------------------------------
# Combined two-phase ("hurdle") evaluation
# --------------------------------------------------------------------------
def evaluate_hurdle(clf_res: dict, reg_estimator, Xr_tr: pd.DataFrame, Xr_te: pd.DataFrame,
                    fire_tr, log_area_tr, log_area_te) -> dict:
    """Score Phase 1 and Phase 2 together on the Phase 1 test fires.

    In practice we do not know in advance whether a fire will burn >= 100 m2, so
    the two phases must be combined into one prediction of ln(area + 1) for
    every new fire. The Phase 2 model is refit on the fires above 100 m2 within
    the Phase 1 TRAINING set only, so no Phase 1 test fire is used for fitting.

    ``clf_res``  output of evaluate_classifier (test probabilities and threshold).
    ``Xr_tr``    Phase 2 model inputs for the Phase 1 training rows.
    ``Xr_te``    Phase 2 model inputs for the Phase 1 test rows.

    Two combinations are scored, against two simple baselines:
      expected value  p * mu        (probability times predicted size)
      hard gate       mu if p >= threshold, else 0
      baseline zero   0 for every fire
      baseline mean   training mean of ln(area + 1) over all fires, zeros included
    """
    fire_tr = np.asarray(fire_tr).astype(bool)
    reg = clone(reg_estimator).fit(Xr_tr[fire_tr], np.asarray(log_area_tr)[fire_tr])
    mu = np.clip(reg.predict(Xr_te), 0, None)
    p, thr, y = clf_res["p_test"], clf_res["threshold"], np.asarray(log_area_te)
    preds = {
        "Expected value (p × size)": p * mu,
        "Hard gate (size if p ≥ threshold, else 0)": np.where(p >= thr, mu, 0.0),
        "Baseline: predict 0": np.zeros_like(y),
        "Baseline: training mean": np.full_like(y, float(np.mean(log_area_tr))),
    }
    out = {k: {"rmse": float(np.sqrt(np.mean((y - v) ** 2))),
               "mae": float(np.mean(np.abs(y - v)))} for k, v in preds.items()}
    return {"metrics": out, "preds": preds, "y": y, "n": int(len(y))}
