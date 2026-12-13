# Report notes: linear baselines and model evaluation (Kofi)

Draft text and numbers for the final report. All numbers come from `notebooks/kofi_linear_and_evaluation.ipynb`, using the shared split and folds in `src/data.py` (seed 42, 104 test observations, 5 folds).

## 1. Abbreviations to define at first use

AUC (area under the receiver operating characteristic curve), ROC (receiver operating characteristic), CV (cross-validation), OOF (out-of-fold), RMSE (root mean squared error), MAE (mean absolute error), MSE (mean squared error), SVM (support vector machine), RBF (radial basis function), SHAP (SHapley Additive exPlanations), RH (relative humidity), DMC (Duff Moisture Code), DC (Drought Code), ISI (Initial Spread Index), FFMC (Fine Fuel Moisture Code), FWI (Fire Weather Index).

## 2. Penalty notation (use everywhere)

We write λ for the L2 penalty weight in both linear models. Larger λ means more shrinkage.

* Ridge minimises the residual sum of squares plus λ‖β‖². scikit-learn calls λ `alpha`.
* Logistic regression minimises the log loss plus (λ/2)‖β‖². scikit-learn uses `C` = 1/λ.

The progress report mixed `C` and `alpha`. This caused a misreading. The Phase 1 curve did not peak at the minimum penalty. C = 0.001 is λ = 1000, which was the strongest penalty on that grid.

## 3. Hyperparameter tuning (methods text)

> Logistic regression: we searched 21 log-spaced values of λ from 10⁻⁴ to 10⁶ (105 model fits with 5-fold stratified CV). We selected λ by mean CV log loss, a proper scoring rule that rewards calibrated probabilities. We also recorded CV AUC and CV balanced accuracy for every λ. The decision threshold was chosen on OOF training probabilities by maximising Youden's J, which is equivalent to maximising balanced accuracy. The test set was not used for any choice.
>
> Ridge regression: we searched 25 log-spaced values of λ from 10⁻⁴ to 10⁸ (125 model fits with 5-fold CV), selected by mean CV RMSE of ln(area + 1). Numeric predictors were standardised and month and day were one-hot encoded inside each CV fold.

Why log loss instead of AUC for logistic regression: AUC depends only on how predictions are ranked. As λ grows, every coefficient shrinks toward zero by roughly the same factor. The ranking, and so the AUC, stops changing. CV AUC therefore levels off at about 0.545 instead of returning to 0.5. In the progress report this made the strongest penalty look best. Log loss does account for how far probabilities are from the outcomes. It has an interior minimum at λ = 316.

## 4. Results

### Phase 1, logistic regression (selected λ = 316, not at the grid edge)

| Metric | CV (OOF, n = 413) | Test (n = 104) |
|---|---|---|
| AUC | 0.524 | 0.552 |
| Log loss | 0.691 | 0.689 |
| Balanced accuracy (threshold 0.513) | 0.540 | 0.559 |
| Sensitivity | 0.755 | 0.778 |
| Specificity | 0.325 | 0.340 |

* The intercept-only model has a CV log loss of 0.692. The selected model improves on this by only 0.0007.
* Predicted probabilities lie between 0.44 and 0.58 for every test observation. The model is close to predicting the base rate (0.52) for everyone.
* At the default 0.5 threshold, the model predicts fire for 83 of 104 test cases, with balanced accuracy 0.517. This explains why AUC and F1 did not agree in the progress report. A model that predicts "fire" for almost everyone gets high sensitivity, and so a high F1, without discriminating at all. Balanced accuracy shows this, so it replaces F1.
* Repeated CV (10 repeats of 5-fold CV on all 517 observations) gives AUC = 0.537 ± 0.052. A single split can move AUC by about 0.05, so small differences between models should not be over-read.

### Phase 2, ridge regression (selected λ = 10⁸, the upper grid edge)

| | Training | CV (OOF) | Test |
|---|---|---|---|
| Ridge, selected λ: RMSE | 1.244 | 1.251 | 1.303 |
| Mean-only model: RMSE | 1.244 | 1.244 | 1.303 |
| Unpenalised (λ = 10⁻⁴): RMSE | 1.123 | 1.285 | 1.445 |

* The CV RMSE curve decreases from 1.282 at λ = 10⁻⁴ to 1.244 by λ = 10⁴ and stays flat to λ = 10⁸. There is no interior minimum. The best ridge model is the λ → ∞ limit, which is the mean-only model. The professor's reading is correct: ridge is choosing the null model. We extended the grid four orders of magnitude, and the result did not change.
* The unpenalised model shows why. It fits the training data somewhat better (RMSE 1.123), but CV and test errors are worse than the mean (1.285 and 1.445). The extra fit is noise. Shrinking it away is the best a linear model can do.
* R² is no longer reported. We use RMSE, MAE and skill against the mean-only model: 1 − RMSE / RMSE(mean only).

### Why linear models find so little (univariate correlations)

* With fire occurrence (n = 517), only month (r = 0.13, 95% confidence interval 0.05 to 0.21) and DC (r = 0.10, 0.01 to 0.18) have intervals that exclude zero.
* With ln(area + 1) among fires (n = 270), no predictor has an interval that excludes zero. The largest is ISI at r = −0.09.
* The largest correlation, 0.13, means any single predictor explains under 2% of the variance. Cortez and Morais (2007) also reported weak predictive ability on these data.

## 5. Changes made in response to each comment

| Professor's comment | What we changed |
|---|---|
| Detail on tuning, grid sizes | Section 3: λ grids, number of fits, selection metric, threshold rule |
| 2-D heatmaps of loss across hyperparameters | `evaluation.plot_tuning_heatmap()` for random forest, SVM and XGBoost (two hyperparameters each; others take their best value) |
| ROC curves, CV and test on one canvas | `evaluation.plot_roc_cv_test()` for every Phase 1 model |
| Avoid R² | Replaced by RMSE, MAE and skill against the mean-only model |
| Replace F1 with balanced accuracy | Done, plus sensitivity and specificity, at a threshold chosen on OOF predictions |
| Logistic peaks at the grid edge | Notation fixed (it was the strongest penalty, not the weakest). Grid widened to 10⁻⁴ to 10⁶. Selection by log loss gives an interior λ = 316 |
| Ridge picks a null model | Confirmed with a grid up to 10⁸ and a comparison with the unpenalised model |
| Consistent terminology | λ everywhere, defined once |
| Predicted vs. true scatter plots for train, CV and test | `evaluation.plot_pred_vs_true()` for every Phase 2 model |
| Self-explanatory plot titles | Every title names the model, the phase and what is plotted |

## 6. Suggested figures and captions

1. `logistic_tuning.png`: Logistic regression, Phase 1. CV log loss (left, used to select λ) and CV AUC (right) across 21 values of λ. Error bars show ±1 SD across 5 folds.
2. `logistic_roc_probabilities.png`: ROC curves for OOF CV and test predictions (left). Test-set predicted probabilities by true class (right). All predictions lie between 0.44 and 0.58.
3. `ridge_tuning.png`: Ridge regression, Phase 2. CV RMSE across 25 values of λ. The curve approaches the mean-only model and never drops below it.
4. `ridge_unpenalised_pred_vs_true.png`: Unpenalised linear regression, predicted vs. observed ln(area + 1) for training, CV and test data. The training fit does not carry over to new data.
5. `univariate_correlations.png`: Correlation of each predictor with fire occurrence (left) and burn size (right), with 95% confidence intervals.

The ridge predicted vs. observed figure (`ridge_pred_vs_true.png`) is a flat line at the mean. It could go in an appendix.

## 7. Notes for the XGBoost work

* `src/evaluation.py` works with any fitted model, including `XGBClassifier`, `XGBRegressor` and `GridSearchCV` objects. Example calls are in section 4 of the notebook.
* SHAP values come from the `shap` package if it is installed (`uv add shap`). Otherwise the code uses XGBoost's built-in TreeSHAP, which gives identical values.
* In a quick local test, the best XGBoost settings sat at the edge of a small grid (lowest learning rate, shallowest trees). The final grid should go further in that direction so the selected values are interior.
* "CV AUC" and "CV RMSE" in the comparison tables are computed on pooled OOF predictions. The values printed by `GridSearchCV` are averages over folds, so they can differ by about 0.01.

## 8. All four models on the same footing (`notebooks/model_evaluation.ipynb`)

Every model uses the shared split (413 train, 104 test for Phase 1; 216 train, 54 test for Phase 2), the same 5 CV folds and the same metrics. "CV" values come from pooled OOF predictions. Repeated CV uses 10 repeats of 5-fold CV on all the data, with hyperparameters fixed at their tuned values.

### Phase 1: fire vs. no fire

| Model | CV AUC | Test AUC | Test balanced accuracy | Sensitivity | Specificity | Repeated CV AUC |
|---|---|---|---|---|---|---|
| Logistic regression | 0.524 | 0.552 | 0.559 | 0.778 | 0.340 | 0.544 ± 0.051 |
| Random forest | 0.586 | 0.725 | 0.648 | 0.556 | 0.740 | 0.605 ± 0.048 |
| SVM (RBF kernel) | 0.526 | 0.582 | 0.548 | 0.796 | 0.300 | 0.478 ± 0.079 |
| XGBoost | 0.581 | 0.608 | 0.584 | 0.648 | 0.520 | 0.555 ± 0.048 |

* The random forest is the best Phase 1 model on every measure.
* Its test AUC of 0.725 is well above its CV AUC (0.586) and repeated CV AUC (0.605). The 104-row test split appears to be a favourable draw. The report should give about 0.6 as the realistic estimate.
* The SVM's repeated CV AUC is below 0.5. Its tuned settings do not generalise beyond the training split.
* For XGBoost Phase 1, the selected max_depth (3) and learning rate (0.27) sit at the top of their search ranges. The search should be widened before drawing conclusions about XGBoost.

### Phase 2: burn size, ln(area + 1), fires only

| Model | Training RMSE | CV RMSE | Test RMSE | Test MAE | Test skill vs. mean-only |
|---|---|---|---|---|---|
| Ridge regression | 1.244 | 1.251 | 1.303 | 1.062 | 0.000 |
| Random forest | 1.100 | 1.256 | 1.287 | 1.057 | 0.012 |
| SVM (RBF kernel) | 0.197 | 1.238 | 1.332 | 1.093 | −0.022 |
| XGBoost (after fix) | 1.204 | 1.267 | 1.298 | 1.073 | 0.004 |

The mean-only model has a test RMSE of 1.303. Repeated CV RMSE is between 1.253 and 1.258 for all four models, with SD about 0.13 to 0.15.

* No model meaningfully beats predicting the mean burn size. The best test skill is 1.2% (random forest).
* The SVM shows the clearest overfitting. Its training RMSE is 0.197, but its test RMSE is worse than the mean. Its large gamma (1.58) lets it fit each training fire almost exactly.
* After the bug fix, XGBoost selects a single heavily pruned tree (1 boosting round, gamma 4.68). In effect it also converges to the mean-only model, like ridge.
* The predicted vs. observed plots show every model compressing its predictions into a narrow band near 2.2. None of them captures the large fires.

### XGBoost bug fixed in this pull request

The Phase 2 tuning in `src/xgb_model.py` maximised RMSE instead of minimising it. It picked the worst settings and the worst boosting round. The earlier saved result (CV RMSE 1.265, test RMSE 1.338) should not be reported. The corrected values are in `results/xgBoost.json`.

### SHAP (XGBoost Phase 1)

Temperature, relative humidity and their ratio have the largest mean |SHAP| values. Higher temperature raises the predicted log-odds of fire. These are the same weather drivers the fire literature emphasises, but their effects are small next to the noise in this dataset. The Phase 2 XGBoost model uses only four features (month, dc_dmc_ratio, DC, temp_rh_ratio), each with a mean |SHAP| under 0.08 on the ln(area + 1) scale.

## 9. Checks that the results are trustworthy

* **Independent recomputation.** Every number in sections 4 and 8 was recomputed with separate plain scikit-learn code. Every value matched. The random forest, SVM and XGBoost test results also match the numbers from each owner's own module.
* **Shuffled-label test.** We randomly shuffled the targets twice and reran every model's full tuning and evaluation. With no real signal, test AUC was 0.42 to 0.57 and Phase 2 test RMSE stayed close to the mean-only model. This means nothing leaks from the test set into training.
* **Tuning makes CV scores optimistic.** On the shuffled data, the tuned random forest and XGBoost still reached CV AUC 0.51 to 0.56, because tuning picks the luckiest setting for the same folds. Our real CV AUCs (0.586 random forest, 0.581 XGBoost) are therefore only modestly above what pure noise produces. The test set and repeated CV give the fairer estimates.
* **The random forest's 0.725 test AUC is a favourable split.** The same tuned random forest, refit on 30 other stratified 80/20 splits, gave test AUC 0.601 ± 0.052 (range 0.481 to 0.693). None of the 30 reached 0.725. The realistic Phase 1 performance of the best model is about 0.60.
