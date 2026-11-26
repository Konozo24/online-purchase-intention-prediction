from pathlib import Path

DATA_DIR = Path("data/raw")  # DataCoSupplyChainDataset.csv
FEATURES_CSV = Path("data/processed/features.csv")  # final feature set written by `python -m src.features`
SAVED_DIR = Path("models/saved")  # fitted pipelines written by src/train.py, read by app.py
TARGET = "late"  # real shipping days > scheduled shipping days (DataCo's Late_delivery_risk)
START_DATE = "2015-03-01"  # Jan-Feb 2015 only warm up the history features
SEED = 42
TEST_SIZE = 0.2
# shortcut: RBF SVC is O(n^2); cap M2 train rows, raise if you have time/RAM
SVM_MAX_ROWS = 20_000

# Each model's decision threshold is tuned to minimise C_FN * missed_late + C_FP * false_alarms on the latest
# VAL_SIZE share of the training period. ~57% of DataCo orders are late, so a 5:1 ratio made "flag every order"
# the best answer; 1:1 is a stated assumption, not a fact.
C_FN = 1  # cost of a late order we failed to flag
C_FP = 1  # cost of flagging an order that arrives on time
VAL_SIZE = 0.2
