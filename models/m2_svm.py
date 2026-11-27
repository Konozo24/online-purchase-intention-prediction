from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC

from src import config

MAX_ROWS = config.SVM_MAX_ROWS  # train.py caps training rows for this workstream


def build(pre):
    # C: how hard misclassified sessions are penalised; gamma: how local (wiggly) the RBF boundary is
    tuned = RandomizedSearchCV(
        make_pipeline(pre, SVC(kernel="rbf")),
        {"svc__C": [0.1, 0.3, 1, 3, 10], "svc__gamma": ["scale", 0.003, 0.01, 0.03, 0.1]},
        n_iter=6,
        cv=3,
        scoring="average_precision",
        random_state=config.SEED,
    )
    return {
        "base": make_pipeline(pre, SVC(kernel="rbf")),  # swap kernel="linear" for the linear variant
        "tuned": tuned,
        "ensemble": make_pipeline(
            pre,
            BaggingClassifier(
                CalibratedClassifierCV(SVC(), cv=3), n_estimators=5, max_samples=0.5, random_state=config.SEED
            ),
        ),
        "advanced": make_pipeline(pre, Nystroem(n_components=300, random_state=config.SEED), LinearSVC()),
    }
