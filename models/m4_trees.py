from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config


def build(pre):
    s = config.SEED
    # Regularise the single tree: limit depth, require bigger leaves, prune weak branches (ccp_alpha)
    tuned = RandomizedSearchCV(
        make_pipeline(pre, DecisionTreeClassifier(random_state=s)),
        {"decisiontreeclassifier__max_depth": [4, 6, 8, 10, 12, 16, None],
         "decisiontreeclassifier__min_samples_leaf": [1, 5, 20, 50, 100, 200],
         "decisiontreeclassifier__criterion": ["gini", "entropy"],
         "decisiontreeclassifier__ccp_alpha": [0, 1e-5, 1e-4, 1e-3]},
        n_iter=20, cv=3, scoring="average_precision", random_state=s)
    return {
        # Default tree grows until every leaf is pure, so it memorises the training sessions
        "base": make_pipeline(pre, DecisionTreeClassifier(random_state=s)),
        "tuned": tuned,
        # Boosting ensemble: each new tree corrects the mistakes of the trees before it
        "ensemble": make_pipeline(pre, HistGradientBoostingClassifier(random_state=s)),
    }
