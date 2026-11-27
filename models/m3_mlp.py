from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.neural_network import MLPClassifier
from src.features import model_pipeline

from src import config


def build(pre):
    mlp = lambda seed=config.SEED, **kw: MLPClassifier(max_iter=200, early_stopping=True, random_state=seed, **kw)
    # Searches network depth/width, L2 penalty (alpha) and step size. Time-ordered folds: plain cv=3 would let
    # later orders train a model scored on earlier ones.
    tuned = RandomizedSearchCV(
        model_pipeline(pre, mlp()),
        {"mlpclassifier__hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128, 64)],
         "mlpclassifier__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
         "mlpclassifier__learning_rate_init": [1e-3, 3e-4]},
        n_iter=6, cv=TimeSeriesSplit(3), scoring="average_precision", random_state=config.SEED)
    return {
        "base": model_pipeline(pre, mlp(hidden_layer_sizes=(64,))),
        "tuned": tuned,
        "ensemble": model_pipeline(pre, VotingClassifier(
            [(f"s{s}", mlp(s, hidden_layer_sizes=(64,))) for s in range(5)], voting="soft")),
    }
