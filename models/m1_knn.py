from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

from src import config

# kNN predicts by comparing each session with every training session, so scoring a fold is the slow part.
# Each tuning fold trains on 20% of the fit rows (~23k sessions) and is scored on 10% (~11k).
TUNE_TRAIN, TUNE_VAL = 0.2, 0.1


def knn(**kwargs):
    """kNN classifier that searches neighbours on all CPU cores."""
    return KNeighborsClassifier(n_jobs=-1, **kwargs)


def build(pre):
    s = config.SEED
    # Distances need comparable scales: make_preprocessor standardises numbers and one-hot encodes categories
    # n_neighbors: how many similar past sessions vote; weights: whether closer sessions count more
    tuned = RandomizedSearchCV(
        make_pipeline(pre, knn()),
        {
            "kneighborsclassifier__n_neighbors": [5, 15, 31, 51, 101],
            "kneighborsclassifier__weights": ["uniform", "distance"],
        },
        n_iter=10,
        cv=StratifiedShuffleSplit(3, train_size=TUNE_TRAIN, test_size=TUNE_VAL, random_state=s),
        scoring="average_precision",
        random_state=s,
    )
    return {
        "base": make_pipeline(pre, knn(n_neighbors=5)),
        "tuned": tuned,
        # Random subspace: 10 kNNs, each measuring distance on a random half of the features, then averaged.
        # Weak features blur the distances; members that skip them see clearer neighbours.
        "ensemble": make_pipeline(
            pre,
            BaggingClassifier(knn(n_neighbors=5), n_estimators=10, max_features=0.5, bootstrap=False, random_state=s),
        ),
    }
