from scipy.stats import uniform
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import make_preprocessor
from src.tuning import SampledCV

# n_neighbors: how many similar past sessions vote, 12 values spread on a roughly log scale from 3 to 301;
# weights: whether closer sessions count more. 12 x 2 = 24 combinations, close to Optuna's 25 trials.
K_VALUES = [3, 5, 9, 15, 25, 41, 61, 81, 101, 151, 201, 301]
WEIGHTS = ["uniform", "distance"]


def knn(**kwargs):
    """kNN classifier that searches neighbours on all CPU cores."""
    return KNeighborsClassifier(n_jobs=-1, **kwargs)


def build():
    pre = make_preprocessor(StandardScaler())  # distances need comparable scales

    # Grid search: kNN has only two settings, so every combination can be checked. Same 30k sample, 3 folds and
    # PR-AUC as the Optuna baseline (models/optuna_all.py), so the two methods can be compared fairly.
    tuned = GridSearchCV(
        make_pipeline(pre, knn()),
        {"kneighborsclassifier__n_neighbors": K_VALUES, "kneighborsclassifier__weights": WEIGHTS},
        scoring="average_precision",
        cv=SampledCV(),
    )
    # Random subspace: 10 kNNs, each measuring distance on a random subset of the features, then averaged.
    # Weak features blur the distances; members that skip them see clearer neighbours. The share of features is a
    # continuous range, which a grid covers poorly, so this tier uses random search with Optuna's ensemble budget.
    bagged = make_pipeline(pre, BaggingClassifier(knn(), n_estimators=10, bootstrap=False, random_state=config.SEED))
    ensemble = RandomizedSearchCV(
        bagged,
        {
            "baggingclassifier__estimator__n_neighbors": K_VALUES,
            "baggingclassifier__estimator__weights": WEIGHTS,
            "baggingclassifier__max_features": uniform(0.3, 0.7),  # 0.3 to 1.0
        },
        n_iter=config.TUNE_TRIALS_ENSEMBLE,
        scoring="average_precision",
        cv=SampledCV(),
        random_state=config.SEED,
    )
    return {"base": make_pipeline(pre, knn(n_neighbors=5)), "tuned": tuned, "ensemble": ensemble}
