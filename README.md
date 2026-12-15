# Dual-phase wildfire prediction in Montesinho Natural Park (STAT 6655)

Ewan Schmelter [@svndog](https://github.com/svndog)  
Worlazi Kofi Dzam [@Worlazidzam](https://github.com/Worlasidzam)  
Kurt Olsen [@kurt-olsen](https://github.com/kurt-olsen)  

Data: [Montesinho forest fire dataset (Kaggle)](https://www.kaggle.com/datasets/anitarostami/montesinho-forest-fire-prediction-dataset), 517 recorded fires, 10 predictors (the `FFMC` and `rain` columns are not in this version).

* **Phase 1** classifies whether a fire burned at least 100 m² (`area > 0` in the file).
* **Phase 2** regresses ln(area + 1) on the fires that did.

Four methods: logistic / ridge regression, random forest, SVM (RBF kernel), XGBoost.

## Where to look
**`notebooks/main_notebook.ipynb` is the single place for results.** It runs every model, evaluates them all the same way, and holds the figures, tables and discussion.

| Output | Location |
|---|---|
| Figures | `notebooks/figures/` |
| Comparison tables and metrics | `results/` (`phase1_comparison.csv`, `phase2_comparison.csv`, `model_comparison.json`) |

## Layout
```
src/data.py            shared data loading, seed (42), test size, CV folds
src/eda.py             EDA figure and data summary table
src/random_forests.py  random forest (Ewan)
src/logistic_ridge.py  logistic / ridge regression (Kofi)
src/svm.py             support vector machine (Kurt)
src/xgb_model.py       XGBoost: features, selection (Ewan), Optuna tuning (Kurt)
src/evaluation.py      shared evaluation, repeated CV, plots, SHAP (Kofi)
notebooks/             main_notebook.ipynb (+ archive/ for older notebooks)
results/               saved metrics
```
Every model uses the same split, seed and folds, so results are directly comparable. Do not re-implement loading or splitting: import from `src/data.py`.

## Setup
```bash
pip install -r requirements.txt      # or: uv add -r requirements.txt
```
The data downloads automatically through `kagglehub` on first use. To use a local CSV instead, set `FOREST_FIRES_CSV=/path/to/forest_fires.csv` before starting Jupyter.

## Run
Open `notebooks/main_notebook.ipynb` from inside the `notebooks/` folder and run all cells (about 3 minutes). Each model can also be run on its own and writes a metrics JSON to `results/`:
```bash
python -m src.random_forests
python -m src.logistic_ridge
python -m src.svm
python -m src.xgb_model
```
Runs are seeded, so the same package versions reproduce the same numbers.
