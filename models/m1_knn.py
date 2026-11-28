from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.ensemble import BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from src import config
from src.tuning import OptunaSearch

# n_neighbors: how many similar past sessions vote (3-301, sampled on a log scale);
# weights: whether closer sessions count more
KNN_SPACE = {"n_neighbors": IntDistribution(3, 301, log=True), "weights": ["uniform", "distance"]}


def knn(**kwargs):
    """kNN classifier that searches neighbours on all CPU cores."""
    return KNeighborsClassifier(n_jobs=-1, **kwargs)


def build(pre):
    # Distances need comparable scales: make_preprocessor standardises numbers and one-hot encodes categories
    tuned = OptunaSearch(make_pipeline(pre, knn()), {f"kneighborsclassifier__{k}": v for k, v in KNN_SPACE.items()})
    # Random subspace: 10 kNNs, each measuring distance on a random subset of the features, then averaged.
    # Weak features blur the distances; members that skip them see clearer neighbours. Tuned over the same kNN
    # settings as the single model, plus the share of features each member sees.
    bagged = make_pipeline(pre, BaggingClassifier(knn(), n_estimators=10, bootstrap=False, random_state=config.SEED))
    ensemble = OptunaSearch(
        bagged,
        {
            **{f"baggingclassifier__estimator__{k}": v for k, v in KNN_SPACE.items()},
            "baggingclassifier__max_features": FloatDistribution(0.3, 1.0),
        },
        n_trials=config.TUNE_TRIALS_ENSEMBLE,
    )
    return {"base": make_pipeline(pre, knn(n_neighbors=5)), "tuned": tuned, "ensemble": ensemble}
