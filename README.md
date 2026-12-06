# Online Purchase Intention Prediction

BMDS2114 Machine Learning group assignment. The task is to predict whether an online shopping session ends in a
purchase (`Revenue` = 1), using the Online Shoppers Purchasing dataset (1M simulated sessions, about 15% buyers).

**Use case:** when a session ends, decide whether to send that visitor a retargeting offer. A missed buyer is
assumed to cost **5×** as much as a wasted offer, so every model's cut-off is chosen to minimise
`5 × missed buyers + 1 × wasted offers` rather than using the default 0.5.

## Workstreams

Each member owns one model family and builds three tiers on the same data split.

| Workstream | File | Base | Tuned | Ensemble |
|---|---|---|---|---|
| m1 kNN | `models/m1_knn.py` | k = 5 | random search over k, weights | random-subspace bagging of kNNs (random search) |
| m2 SVM | `models/m2_svm.py` | RBF SVC | tuned C, gamma | bagged calibrated SVCs |
| m3 MLP | `models/m3_mlp.py` | one hidden layer (64) | tuned layers, alpha, learning rate | 5-seed MLP ensemble |
| m4 Trees | `models/m4_trees.py` | decision tree | pruned / regularised tree | random forest |

`models/optuna_all.py` holds a **fixed Optuna baseline** of the tuned and ensemble tiers for all four families.
Members can switch their own file to another tuning method (grid, random, halving search ...) and compare it
against this baseline.

## Setup

```bash
pip install -r requirements.txt
```

Requires Python 3.12. The raw data ships gzipped (`data/raw/online_shoppers.csv.gz`) because of GitHub's file
size limit, and the code reads it directly.

## Pipeline

```bash
python -m src.features            # 1. rebuild data/processed/features.csv from the raw data (optional, it is committed)
python -m src.train m1            # 2. train one workstream: base, tuned, ensemble -> results/m1_knn.csv
python -m src.train m1 tuned      #    ... or a single tier
python -m src.train_optuna        # 3. train the shared Optuna baseline -> results/optuna_baseline.csv
python -m src.evaluate            # 4. analyse every saved model -> reports/evaluation/
streamlit run app.py              # 5. prototype: score a session and get an offer decision
```

Running `python -m src.train` with no arguments retrains **all four** workstreams (over an hour) and overwrites
every results file. Members should normally pass their own workstream.

Trained models are saved (compressed) to `models/saved/` and committed, so a fresh clone can run `evaluate` and the app
without retraining. After retraining, commit the changed `.joblib` files too.

## Shared settings (`src/config.py`)

These are the same for every workstream, so the results are comparable:

| Setting | Value |
|---|---|
| Sample | 200,000 sessions (seed 42) from the 1M |
| Split | stratified 70 / 15 / 15 train / validation / test (no dates exist for a time split) |
| Features | 13 raw + 6 engineered (`src/features.py`); anonymous ID codes dropped |
| Class imbalance | no resampling; handled by the cost-tuned threshold |
| Tuning budget | 3-fold CV on a 30k sample, PR-AUC; 25 trials (tuned), 12 (ensemble) |
| Threshold | chosen on the validation split to minimise `5·FN + 1·FP` |
| Training rows | Same stratified training split for every workstream; m2 uses a Nyström RBF approximation |

## Project structure

```
app.py                  Streamlit prototype
data/
  raw/                  online_shoppers.csv.gz
  processed/            features.csv (sample + engineered features)
models/
  m1_knn.py ... m4_trees.py   each member's model definitions: build() -> {"base", "tuned", "ensemble"}
  optuna_all.py         fixed Optuna baseline for all four families
  saved/                trained models (.joblib, compressed, committed)
notebooks/
  eda.ipynb             exploratory data analysis
reports/evaluation/     metrics, bootstrap intervals, PR curves, confusion matrices, subgroups, errors, importance
results/                test scores: one CSV per workstream + optuna_baseline.csv
src/
  config.py             shared paths and settings
  data.py               load and sample sessions, stratified split
  features.py           feature engineering and preprocessing pipeline
  tuning.py             OptunaSearch (Optuna as a scikit-learn estimator); SampledCV (same budget for other searches)
  train.py              train, threshold-tune, save and score models
  train_optuna.py       train the shared Optuna baseline
  evaluate.py           bootstrap CIs, subgroup, error and permutation-importance analysis
tests/test_smoke.py     end-to-end smoke tests
```

## Changing your own model

1. Edit only your `models/mX_*.py`. Keep `build()` returning a dict of tiers. Start each model with
   `make_pipeline(pre, ...)`, where `pre = make_preprocessor(<your scaler or None>)` from `src/features.py`.
2. For a fair comparison with the baseline, tune with `scoring="average_precision"` and `cv=SampledCV()` from
   `src/tuning.py` (the same 30k sample and 3 folds as Optuna). See `models/m1_knn.py` for an example.
3. Run `python -m src.train mX`, then commit your `results/mX_*.csv`.

## Development

```bash
pytest tests/                 # smoke tests
ruff check . && ruff format . # PEP 8 lint and format (line length 120, see ruff.toml)
```
