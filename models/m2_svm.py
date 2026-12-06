
from scipy.stats import loguniform

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src import config
from src.features import make_preprocessor
from src.tuning import SampledCV


# ==========================================
# CONFIGURATION
# ==========================================

# Use the full shared fitting split for the final refit.
# SampledCV still limits the rows used during
# hyperparameter search.

MAX_ROWS = None

NYSTROEM_COMPONENTS = 300

TUNED_ITERATIONS = config.TUNE_TRIALS
ENSEMBLE_ITERATIONS = config.TUNE_TRIALS_ENSEMBLE

N_JOBS = 2


# ==========================================
# CALIBRATED LINEAR SVM
# ==========================================

def make_calibrated_svm():
    """Linear SVM with calibrated purchase probabilities."""

    return CalibratedClassifierCV(
        estimator=LinearSVC(
            C=1.0,
            dual=False,
            max_iter=5000,
            random_state=config.SEED,
        ),
        method="sigmoid",
        cv=3,
        ensemble=False,
        n_jobs=1,
    )


# ==========================================
# SHARED SVM PIPELINE
# ==========================================

def make_svm_pipeline(classifier):
    """Shared preprocessing and approximate RBF feature mapping."""

    return make_pipeline(
        make_preprocessor(StandardScaler()),

        Nystroem(
            kernel="rbf",
            n_components=NYSTROEM_COMPONENTS,
            random_state=config.SEED,
        ),

        classifier,
    )


def build(scoring="average_precision"):

    # ==========================================
    # 1. BASE SVM
    # ==========================================

    base = make_svm_pipeline(
        make_calibrated_svm()
    )


    # ==========================================
    # 2. TUNED SVM
    # ==========================================

    tuned_pipeline = make_svm_pipeline(
        make_calibrated_svm()
    )

    tuned_space = {
        "calibratedclassifiercv__estimator__C":
            loguniform(0.01, 100),

        "nystroem__gamma":
            loguniform(1e-4, 1),
    }

    tuned = RandomizedSearchCV(
        estimator=tuned_pipeline,
        param_distributions=tuned_space,
        n_iter=TUNED_ITERATIONS,
        scoring=scoring,
        cv=SampledCV(n_splits=3),
        random_state=config.SEED,
        n_jobs=N_JOBS,
        refit=True,
        verbose=2,
        return_train_score=False,
        pre_dispatch=N_JOBS,
        error_score="raise",
    )


    # ==========================================
    # 3. ENSEMBLE SVM
    # ==========================================

    bagging_svm = BaggingClassifier(
        estimator=make_calibrated_svm(),
        n_estimators=5,
        max_samples=0.7,
        max_features=1.0,
        bootstrap=False,
        random_state=config.SEED,
        n_jobs=1,
    )

    ensemble_pipeline = make_svm_pipeline(
        bagging_svm
    )

    ensemble_space = {
    "baggingclassifier__estimator__estimator__C":
        loguniform(0.01, 100),

    "nystroem__gamma":
        loguniform(1e-4, 1),

    "baggingclassifier__n_estimators":
        [3, 5],

    "baggingclassifier__max_samples":
        [0.5, 0.7, 0.9],

    "baggingclassifier__bootstrap":
        [True, False],

    "nystroem__n_components":
    [300, 500],

    "baggingclassifier__estimator__estimator__class_weight":
    [None, "balanced"],
}

    ensemble = RandomizedSearchCV(
        estimator=ensemble_pipeline,
        param_distributions=ensemble_space,
        n_iter=ENSEMBLE_ITERATIONS,
        scoring=scoring,
        cv=SampledCV(n_splits=3),
        random_state=config.SEED,
        n_jobs=N_JOBS,
        refit=True,
        verbose=2,
        return_train_score=False,
        pre_dispatch=N_JOBS,
        error_score="raise",
    )


    return {
        "base": base,
        "tuned": tuned,
        "ensemble": ensemble,
    }
