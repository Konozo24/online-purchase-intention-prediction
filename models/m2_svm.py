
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

# number of components for the Nystroem kernel approximation
# kernel better but cost many memory and time, so we use a smaller number of components
NYSTROEM_COMPONENTS = 300

# number of iterations for hyperparameter tuning and ensemble search
TUNED_ITERATIONS = config.TUNE_TRIALS
ENSEMBLE_ITERATIONS = config.TUNE_TRIALS_ENSEMBLE

N_JOBS = 2


def make_calibrated_svm():
    """Linear SVM with calibrated purchase probabilities."""

# calibratedclassifiercv is change decision function to probability, which is needed for the ensemble model
# choose dual=False for LinearSVC when n_samples > n_features, which is the case here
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



def make_svm_pipeline(classifier):
    """Shared preprocessing and approximate RBF feature mapping."""


    # median imputation and standard scaling are applied to the features before the SVM classifier
    # allows the SVM to work with features that have different scales and distributions
    return make_pipeline(
        make_preprocessor(StandardScaler()),

        Nystroem(
            kernel="rbf",
            n_components=NYSTROEM_COMPONENTS,
            random_state=config.SEED,
        ),

        classifier,
    )


def build():

    # ap to summarize the precision-recall curve, which is more informative than accuracy for imbalanced datasets
    scoring = "average_precision"

    # baseline model with default hyperparameters, used for comparison with tuned and ensemble models
    base = make_svm_pipeline(
        make_calibrated_svm()
    )

    # hyperparameter tuning for the SVM model using randomized search with cross-validation
    # tuned model is expected to perform better than the baseline model by finding optimal hyperparameters
    tuned_pipeline = make_svm_pipeline(
        make_calibrated_svm()
    )

    # hyperparameter search space for the SVM model, including regularization parameter C and kernel width gamma
    # loguniform distribution is used to sample values for C and gamma, which allows for a
    # wide range of values to be explored during the search

    tuned_space = {
        "calibratedclassifiercv__estimator__C":
        # C: margin-violation penalty. Small = stronger regularisation.
        # Log-uniform sampling explores each tenfold range equally.
            loguniform(0.01, 100),

        # gamma: reach of the RBF mapping. Small = smooth/wide influence,
        # large = local patterns.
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


    # ensemble model with bagging of calibrated SVMs, which can improve performance and reduce variance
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

    # C and gamma: same ranges as the tuned model. The extra
    # "estimator__estimator" level is needed because the SVM sits inside
    # CalibratedClassifierCV, which sits inside BaggingClassifier.
    "baggingclassifier__estimator__estimator__C":
        loguniform(0.01, 100),

    "nystroem__gamma":
        loguniform(1e-4, 1),
        
    # ensemble size: more members reduce variance but cost more time.
    "baggingclassifier__n_estimators":
        [3, 5],

    # share of fitting rows for each member: smaller = more variance, but faster.
    "baggingclassifier__max_samples":
        [0.5, 0.7, 0.9],

    # true = sample with replacement
    # false = sample without replacement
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
