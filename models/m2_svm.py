
from scipy.stats import loguniform

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config
from src.features import make_preprocessor
from src.tuning import SampledCV


# ==========================================
# CONFIGURATION
# ==========================================

# Nyström approximates the RBF feature map, so m2 can use the same complete
# training split as the other workstreams.  `src.train` only subsamples a
# workstream when its module exposes a finite MAX_ROWS value.
MAX_ROWS = None

NYSTROEM_COMPONENTS = 300

TUNED_ITERATIONS = config.TUNE_TRIALS
ENSEMBLE_ITERATIONS = config.TUNE_TRIALS_ENSEMBLE

N_JOBS = 2


def build(scoring="average_precision"):

    # ==========================================
    # 1. BASE SVM
    # ==========================================

    base = make_pipeline(
        make_preprocessor(StandardScaler()),
        Nystroem(
            kernel="rbf",
            n_components=NYSTROEM_COMPONENTS,
            random_state=config.SEED,
        ),
        SVC(
            kernel="linear",
            probability=True,
            cache_size=512,
            random_state=config.SEED
        )
    )

    # ==========================================
    # 2. TUNED SVM
    # ==========================================

    tuned_pipeline = make_pipeline(
        make_preprocessor(StandardScaler()),
        Nystroem(
            kernel="rbf",
            n_components=NYSTROEM_COMPONENTS,
            random_state=config.SEED,
        ),
        SVC(
            kernel="linear",
            probability=True,
            cache_size=512,
            random_state=config.SEED
        )
    )

    tuned_space = {
        "svc__C": loguniform(0.01, 100),
        "nystroem__gamma": loguniform(1e-4, 1),
        "svc__shrinking": [True, False]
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
        verbose=1,
        return_train_score=False,
        pre_dispatch=N_JOBS,
        error_score="raise"
    )

    # ==========================================
    # 3. ENSEMBLE SVM
    # ==========================================

    svm = SVC(
        kernel="linear",
        cache_size=512,
        random_state=config.SEED
    )

    calibrated_svm = CalibratedClassifierCV(
        estimator=svm,
        method="sigmoid",
        cv=3
    )

    bagging_svm = BaggingClassifier(
        estimator=calibrated_svm,
        n_estimators=5,
        max_samples=0.7,
        max_features=1.0,
        bootstrap=False,
        random_state=config.SEED,
        n_jobs=1
    )

    ensemble_pipeline = make_pipeline(
        make_preprocessor(StandardScaler()),
        Nystroem(
            kernel="rbf",
            n_components=NYSTROEM_COMPONENTS,
            random_state=config.SEED,
        ),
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
            [1.0],

        "baggingclassifier__bootstrap":
            [False]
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
        verbose=1,
        return_train_score=False,
        pre_dispatch=N_JOBS,
        error_score="raise"
    )

    return {
        "base": base,
        "tuned": tuned,
        "ensemble": ensemble
    }
