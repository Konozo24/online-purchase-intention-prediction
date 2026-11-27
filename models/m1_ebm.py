from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

from src import config
from src.features import model_pipeline

TUNE_ROWS = 20_000  # each tuning fold trains on at most this many of the orders just before its validation block
TUNE_BAGS = 4  # EBM averages `outer_bags` models internally; 4 instead of 14 keeps the search to minutes


def build(pre):
    # EBM takes the raw columns (it bins numbers, handles text categories and NaN itself), so its per-feature
    # risk curves read in real units ("promised_days"), not one-hot / scaled columns.
    ebm = lambda **kw: ExplainableBoostingClassifier(random_state=config.SEED, **kw)
    # Time-ordered folds: random folds would let later orders train a model scored on earlier ones
    tuned = RandomizedSearchCV(
        ebm(outer_bags=TUNE_BAGS),
        {"learning_rate": [0.005, 0.015, 0.03, 0.05],
         "interactions": [0, 5, 10, 20],  # how many feature pairs it may learn
         "max_bins": [64, 256, 1024],  # how finely numeric features are cut
         "min_samples_leaf": [4, 20, 50],  # regularisation: fewer, larger bins per split
         "max_leaves": [2, 3]},
        n_iter=8, cv=TimeSeriesSplit(3, max_train_size=TUNE_ROWS), scoring="average_precision",
        random_state=config.SEED)
    # Soft voting over three different model families: additive (EBM), linear (LR) and boosted trees (HGB).
    # LR / HGB need the one-hot preprocessor; the EBM keeps the raw columns.
    ensemble = VotingClassifier([
        ("ebm", ebm()),
        ("lr", model_pipeline(pre, LogisticRegression(max_iter=2000))),
        ("hgb", model_pipeline(pre, HistGradientBoostingClassifier(random_state=config.SEED))),
    ], voting="soft")
    return {"base": ebm(), "tuned": tuned, "ensemble": ensemble}
