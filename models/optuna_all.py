"""Shared Optuna baseline: a tuned model and a tuned ensemble for each of the four model families.

kNN, SVM, MLP and tree models are all tuned with the same Optuna search and budget (PR-AUC, 3-fold CV on a 30k
sample)
Trained by `python -m src.train_optuna`, saved as mX_tuned_optuna / mX_ensemble_optuna.
"""

from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.features import make_preprocessor
from src.tuning import OptunaSearch


def _prefixed(prefix, space):
    return {f"{prefix}__{k}": v for k, v in space.items()}


def build_m1():
    pre = make_preprocessor(StandardScaler())  # distances need comparable scales
    space = {"n_neighbors": IntDistribution(3, 301, log=True), "weights": ["uniform", "distance"]}
    knn = KNeighborsClassifier(n_jobs=-1)
    # Random subspace: 10 kNNs, each on a random share of the features
    bagged = BaggingClassifier(knn, n_estimators=10, bootstrap=False, random_state=config.SEED)
    ens_space = {
        **_prefixed("baggingclassifier__estimator", space),
        "baggingclassifier__max_features": FloatDistribution(0.3, 1.0),
    }
    return {
        "tuned": OptunaSearch(make_pipeline(pre, knn), _prefixed("kneighborsclassifier", space)),
        "ensemble": OptunaSearch(make_pipeline(pre, bagged), ens_space, n_trials=config.TUNE_TRIALS_ENSEMBLE),
    }


def build_m2():
    pre = make_preprocessor(StandardScaler())  # the RBF kernel is distance-based
    space = {"C": FloatDistribution(0.01, 100, log=True), "gamma": FloatDistribution(1e-4, 1, log=True)}
    # 5 calibrated SVMs, each on a random half of the rows, probabilities averaged
    bagged = BaggingClassifier(
        CalibratedClassifierCV(SVC(), cv=3), n_estimators=5, max_samples=0.5, random_state=config.SEED
    )
    return {
        "tuned": OptunaSearch(make_pipeline(pre, SVC(kernel="rbf")), _prefixed("svc", space)),
        "ensemble": OptunaSearch(
            make_pipeline(pre, bagged),
            _prefixed("baggingclassifier__estimator__estimator", space),
            n_trials=config.TUNE_TRIALS_ENSEMBLE,
        ),
    }


def build_m3():
    pre = make_preprocessor(StandardScaler())  # gradient descent trains better on similar scales
    space = {
        "hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128, 64)],
        "alpha": FloatDistribution(1e-6, 1e-1, log=True),
        "learning_rate_init": FloatDistribution(1e-4, 1e-2, log=True),
    }
    mlp = MLPClassifier(max_iter=200, early_stopping=True, random_state=config.SEED)
    # Seed ensemble: 5 MLPs on all rows, differing only in their starting weights
    seeds = BaggingClassifier(mlp, n_estimators=5, bootstrap=False, random_state=config.SEED)
    return {
        "tuned": OptunaSearch(make_pipeline(pre, mlp), _prefixed("mlpclassifier", space)),
        "ensemble": OptunaSearch(
            make_pipeline(pre, seeds),
            _prefixed("baggingclassifier__estimator", space),
            n_trials=config.TUNE_TRIALS_ENSEMBLE,
        ),
    }


def build_m4():
    pre = make_preprocessor(None)  # trees need no scaling
    tree_space = {
        "max_depth": IntDistribution(3, 30),
        "min_samples_leaf": IntDistribution(1, 500, log=True),
        "criterion": ["gini", "entropy"],
        "ccp_alpha": FloatDistribution(1e-7, 1e-2, log=True),
    }
    forest_space = {
        "max_depth": [8, 12, 16, 24, None],
        "min_samples_leaf": IntDistribution(1, 100, log=True),
        "max_features": FloatDistribution(0.1, 0.8),
    }
    tree = DecisionTreeClassifier(random_state=config.SEED)
    forest = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=config.SEED)
    return {
        "tuned": OptunaSearch(make_pipeline(pre, tree), _prefixed("decisiontreeclassifier", tree_space)),
        "ensemble": OptunaSearch(
            make_pipeline(pre, forest),
            _prefixed("randomforestclassifier", forest_space),
            n_trials=config.TUNE_TRIALS_ENSEMBLE,
        ),
    }


BUILDS = {"m1": build_m1, "m2": build_m2, "m3": build_m3, "m4": build_m4}
