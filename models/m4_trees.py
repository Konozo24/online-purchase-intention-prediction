from sklearn.ensemble import BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config


def build(pre):
    s = config.SEED
    return {
        "base": make_pipeline(pre, RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)),
        "ensemble": make_pipeline(pre, BaggingClassifier(DecisionTreeClassifier(), n_estimators=50,
                                                         n_jobs=-1, random_state=s)),
        "advanced": make_pipeline(pre, HistGradientBoostingClassifier(random_state=s)),
    }
