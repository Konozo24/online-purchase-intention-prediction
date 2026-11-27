from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline

from src import config


def mlp(seed=config.SEED, **kwargs):
    """MLP that holds back 10% of its training rows and stops once their score stops improving."""
    return MLPClassifier(max_iter=200, early_stopping=True, random_state=seed, **kwargs)


def build(pre):
    # Searches network depth/width, L2 penalty (alpha) and step size
    tuned = RandomizedSearchCV(
        make_pipeline(pre, mlp()),
        {
            "mlpclassifier__hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128, 64)],
            "mlpclassifier__alpha": [1e-5, 1e-4, 1e-3, 1e-2],
            "mlpclassifier__learning_rate_init": [1e-3, 3e-4],
        },
        n_iter=6,
        cv=3,
        scoring="average_precision",
        random_state=config.SEED,
    )
    return {
        "base": make_pipeline(pre, mlp(hidden_layer_sizes=(64,))),
        "tuned": tuned,
        "ensemble": make_pipeline(
            pre, VotingClassifier([(f"s{s}", mlp(s, hidden_layer_sizes=(64,))) for s in range(5)], voting="soft")
        ),
    }
