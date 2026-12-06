from pathlib import Path

RAW_CSV = Path("data/raw/online_shoppers.csv.gz")  # 1M sessions, gzipped to stay under GitHub's 100 MB limit
FEATURES_CSV = Path("data/processed/features.csv")  # written by `python -m src.features`
SAVED_DIR = Path("models/saved")  # fitted models from src/train.py, loaded by the app
RESULTS_DIR = Path("results")  # test scores, one CSV per workstream
OPTUNA_RESULTS_CSV = RESULTS_DIR / "optuna_baseline.csv"  # from src/train_optuna.py
TARGET = "Revenue"  # 1 = the session bought
SEED = 42

SAMPLE_ROWS = 200_000

# Stratified 70 / 15 / 15 train / validation / test. Random, not by time: the data has a month but no year.
TEST_SIZE = 0.15
VAL_SIZE = 0.15 / (1 - TEST_SIZE)  # 15% of all rows, as a share of the 85% left after test

# Same tuning budget for every workstream: trials scored by 3-fold CV on a TUNE_ROWS sample.
# Ensembles get fewer trials because each trial fits several models.
TUNE_ROWS = 30_000
TUNE_TRIALS = 25
TUNE_TRIALS_ENSEMBLE = 12

# Business cost = C_FN * missed buyers + C_FP * wasted offers; each model's cut-off minimises it on validation.
C_FN = 5  # buyer who got no offer
C_FP = 1  # offer sent to a non-buyer
