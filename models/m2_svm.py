from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from src.features import model_pipeline
from sklearn.svm import SVC, LinearSVC

from src import config

MAX_ROWS = config.SVM_MAX_ROWS  # train.py caps training rows for this workstream
TUNE_ROWS = 8_000  # RBF SVC is O(n^2), so each tuning fold trains on at most this many of the orders before it


def build(pre):
    # C: how hard misclassified orders are penalised; gamma: how local (wiggly) the RBF boundary is
    tuned = RandomizedSearchCV(
        model_pipeline(pre, SVC(kernel="rbf")),
        {"svc__C": [0.1, 0.3, 1, 3, 10], "svc__gamma": ["scale", 0.003, 0.01, 0.03, 0.1]},
        n_iter=6, cv=TimeSeriesSplit(3, max_train_size=TUNE_ROWS), scoring="average_precision",
        random_state=config.SEED)
    return {
        "base": model_pipeline(pre, SVC(kernel="rbf")),  # swap kernel="linear" for the linear variant
        "tuned": tuned,
        "ensemble": model_pipeline(pre, BaggingClassifier(CalibratedClassifierCV(SVC(), cv=3), n_estimators=5,
                                                         max_samples=0.5, random_state=config.SEED)),
        "advanced": model_pipeline(pre, Nystroem(n_components=300, random_state=config.SEED), LinearSVC()),
    }
