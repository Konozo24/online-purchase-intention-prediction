from scipy.stats import randint, uniform
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import make_preprocessor
from src.tuning import SampledCV

# n_neighbors: how many similar past sessions vote, any whole number from 3 to 301;
# weights: whether closer sessions count more.
K_RANGE = randint(3, 302)
WEIGHTS = ["uniform", "distance"]


def knn(**kwargs):
    """kNN classifier that searches neighbours on all CPU cores."""
    return KNeighborsClassifier(n_jobs=-1, **kwargs)


def build():
    pre = make_preprocessor(StandardScaler())  # distances need comparable scales

    # Random search, as in the other workstreams: Optuna's 25-trial budget, same 30k sample, 3 folds and PR-AUC as
    # the Optuna baseline (models/optuna_all.py), so the two methods can be compared fairly.
    tuned = RandomizedSearchCV(
        make_pipeline(pre, knn()),
        {"kneighborsclassifier__n_neighbors": K_RANGE, "kneighborsclassifier__weights": WEIGHTS},
        n_iter=config.TUNE_TRIALS,
        scoring="average_precision",
        cv=SampledCV(),
        random_state=config.SEED,
    )
    # Random subspace: 10 kNNs, each measuring distance on a random subset of the features, then averaged.
    # Weak features blur the distances; members that skip them see clearer neighbours. The share of features is a
    # continuous range, searched at random with Optuna's ensemble budget.
    bagged = make_pipeline(pre, BaggingClassifier(knn(), n_estimators=10, bootstrap=False, random_state=config.SEED))
    ensemble = RandomizedSearchCV(
        bagged,
        {
            "baggingclassifier__estimator__n_neighbors": K_RANGE,
            "baggingclassifier__estimator__weights": WEIGHTS,
            "baggingclassifier__max_features": uniform(0.3, 0.7),  # 0.3 to 1.0
        },
        n_iter=config.TUNE_TRIALS_ENSEMBLE,
        scoring="average_precision",
        cv=SampledCV(),
        random_state=config.SEED,
    )
    return {"base": make_pipeline(pre, knn(n_neighbors=5)), "tuned": tuned, "ensemble": ensemble}
