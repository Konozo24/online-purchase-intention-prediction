from imblearn.ensemble import BalancedBaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from src.features import model_pipeline

from src import config

TUNE_ROWS = 30_000  # each tuning fold trains on at most this many of the orders just before its validation block


def build(pre):
    lr = lambda **kw: LogisticRegression(class_weight="balanced", max_iter=2000, **kw)
    # Time-ordered folds: random folds would let later orders train a model scored on earlier ones
    tuned = RandomizedSearchCV(
        model_pipeline(pre, lr(solver="liblinear")),
        {"logisticregression__C": [0.001, 0.01, 0.05, 0.1, 0.5, 1, 5],
         "logisticregression__penalty": ["l1", "l2"]},
        n_iter=8, cv=TimeSeriesSplit(3, max_train_size=TUNE_ROWS), scoring="average_precision",
        random_state=config.SEED)
    return {
        "base": model_pipeline(pre, lr()),
        "tuned": tuned,
        # each bag undersamples the on-time orders to match the late ones, so every LR sees a balanced set
        "ensemble": model_pipeline(pre, BalancedBaggingClassifier(
            LogisticRegression(max_iter=2000), n_estimators=10, random_state=config.SEED)),
        "advanced": model_pipeline(pre, lr(solver="saga", penalty="elasticnet", l1_ratio=0.5, C=0.1)),
    }
