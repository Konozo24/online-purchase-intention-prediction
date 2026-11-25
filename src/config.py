from pathlib import Path

DATA_DIR = Path("data/raw")  # the olist_*_dataset.csv files
FEATURES_CSV = Path("data/processed/features.csv")  # final feature set written by `python -m src.features`
SAVED_DIR = Path("models/saved")  # fitted pipelines written by src/train.py, read by app.py
TARGET = "late"  # delivered after the estimated delivery date
START_DATE = "2017-01-01"  # 2016 has only ~300 orders over 3 odd months; still used as history
SEED = 42
TEST_SIZE = 0.2
# shortcut: RBF SVC is O(n^2); cap M2 train rows, raise if you have time/RAM
SVM_MAX_ROWS = 20_000

# Class imbalance: each model's decision threshold is tuned to minimise C_FN * missed_late + C_FP * false_alarms
# on the latest VAL_SIZE share of the training period. The 5:1 ratio is a stated assumption, not a fact.
C_FN = 5  # cost of a late order we failed to flag
C_FP = 1  # cost of flagging an order that arrives on time
VAL_SIZE = 0.2
