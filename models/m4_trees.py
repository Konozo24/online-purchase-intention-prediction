from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from src.features import model_pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config


def build(pre):
    s = config.SEED
    # Regularise the forest: shallower trees, bigger leaves, fewer features per split. Time-ordered folds.
    tuned = RandomizedSearchCV(
        model_pipeline(pre, RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)),
        {"randomforestclassifier__max_depth": [6, 10, 16, None],
         "randomforestclassifier__min_samples_leaf": [1, 5, 20, 50],
         "randomforestclassifier__max_features": ["sqrt", 0.3, 0.5]},
        n_iter=8, cv=TimeSeriesSplit(3), scoring="average_precision", random_state=s)
    return {
        "base": model_pipeline(pre, RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)),
        "tuned": tuned,
        "ensemble": model_pipeline(pre, BaggingClassifier(DecisionTreeClassifier(), n_estimators=50,
                                                         n_jobs=-1, random_state=s)),
        "advanced": model_pipeline(pre, HistGradientBoostingClassifier(random_state=s)),
    }
