from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from src.features import model_pipeline

from src import config


def build(pre):
    mlp = lambda seed=config.SEED, **kw: MLPClassifier(max_iter=200, early_stopping=True, random_state=seed, **kw)
    deep = RandomizedSearchCV(
        model_pipeline(pre, mlp()),
        {"mlpclassifier__hidden_layer_sizes": [(128, 64), (128, 64, 32), (256, 128, 64)],
         "mlpclassifier__alpha": [1e-5, 1e-4, 1e-3],
         "mlpclassifier__learning_rate_init": [1e-3, 3e-4]},
        n_iter=5, cv=3, scoring="roc_auc", random_state=config.SEED)
    return {
        "base": model_pipeline(pre, mlp(hidden_layer_sizes=(64,))),
        "ensemble": model_pipeline(pre, VotingClassifier(
            [(f"s{s}", mlp(s, hidden_layer_sizes=(64,))) for s in range(5)], voting="soft")),
        "advanced": deep,
    }
