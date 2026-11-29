from pathlib import Path

RAW_CSV = Path("data/raw/online_shoppers.csv.gz")  # 1M simulated sessions, gzipped to fit under GitHub's 100 MB limit
FEATURES_CSV = Path("data/processed/features.csv")  # final feature set written by `python -m src.features`
SAVED_DIR = Path("models/saved")  # fitted pipelines written by src/train.py, read by app.py
RESULTS_CSV = Path("results.csv")  # test scores of every trained model, one row each, updated by src/train.py
OPTUNA_RESULTS_CSV = Path("results_optuna.csv")  # test scores of the shared Optuna baseline, from src/train_optuna.py
TARGET = "Revenue"  # 1 = the session ended in a purchase
SEED = 42
# The 1M simulated sessions are far more than the models need (AUC is ~0.97 on a 300k sample) and RBF SVM / kNN
# would take hours on all of them.
SAMPLE_ROWS = 200_000
# Random stratified 70 / 15 / 15: there is no date (only Month, no year), so a time split is impossible.
TEST_SIZE = 0.15  # share of all sessions
VAL_SIZE = 0.15 / (1 - TEST_SIZE)  # 15% of all sessions, expressed as a share of the 85% that is not test
# Equal Optuna tuning budget for every workstream (src/tuning.py): trials scored by 3-fold CV on a 30k sample.
# Ensembles get fewer trials because each trial trains 5-10 models.
TUNE_ROWS = 30_000
TUNE_TRIALS = 25
TUNE_TRIALS_ENSEMBLE = 12
# shortcut: RBF SVC is O(n^2); cap M2 train rows, raise if you have time/RAM
SVM_MAX_ROWS = 20_000

# Each model's decision threshold is tuned to minimise C_FN * missed_buyers + C_FP * false_alarms on the validation
# set. Use case: sessions flagged as buyers get a retargeting ad / offer. Missing a real buyer loses a sale, a
# wasted ad costs little, so 5:1 is a stated assumption, not a fact.
C_FN = 5  # cost of a buyer we failed to flag
C_FP = 1  # cost of flagging a session that does not buy
