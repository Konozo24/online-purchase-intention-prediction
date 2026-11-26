from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier
from sklearn.kernel_approximation import Nystroem
from src.features import model_pipeline
from sklearn.svm import SVC, LinearSVC

from src import config

MAX_ROWS = config.SVM_MAX_ROWS  # train.py caps training rows for this workstream


def build(pre):
    return {
        "base": model_pipeline(pre, SVC(kernel="rbf")),  # swap kernel="linear" for the linear variant
        "ensemble": model_pipeline(pre, BaggingClassifier(CalibratedClassifierCV(SVC(), cv=3), n_estimators=5,
                                                         max_samples=0.5, random_state=config.SEED)),
        "advanced": model_pipeline(pre, Nystroem(n_components=300, random_state=config.SEED), LinearSVC()),
    }
