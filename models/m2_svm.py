from optuna.distributions import FloatDistribution
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.features import make_preprocessor
from src.tuning import OptunaSearch

MAX_ROWS = config.SVM_MAX_ROWS  # train.py caps training rows for this workstream
# C: how hard misclassified sessions are penalised; gamma: how local (wiggly) the RBF boundary is.
# Both span several orders of magnitude, so they are sampled on a log scale.
SVM_SPACE = {"C": FloatDistribution(0.01, 100, log=True), "gamma": FloatDistribution(1e-4, 1, log=True)}


def build():
    pre = make_preprocessor(StandardScaler())  # the RBF kernel is distance-based
    tuned = OptunaSearch(make_pipeline(pre, SVC(kernel="rbf")), {f"svc__{k}": v for k, v in SVM_SPACE.items()})
    # 5 SVMs, each on a random half of the rows; calibration turns each SVM's score into a probability to average.
    # Tuned over the same C and gamma as the single SVM.
    bagged = make_pipeline(
        pre,
        BaggingClassifier(
            CalibratedClassifierCV(SVC(), cv=3), n_estimators=5, max_samples=0.5, random_state=config.SEED
        ),
    )
    ensemble = OptunaSearch(
        bagged,
        {f"baggingclassifier__estimator__estimator__{k}": v for k, v in SVM_SPACE.items()},
        n_trials=config.TUNE_TRIALS_ENSEMBLE,
    )
    return {
        "base": make_pipeline(pre, SVC(kernel="rbf")),  # swap kernel="linear" for the linear variant
        "tuned": tuned,
        "ensemble": ensemble,
    }
