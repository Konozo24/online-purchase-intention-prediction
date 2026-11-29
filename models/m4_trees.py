from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.features import make_preprocessor
from src.tuning import OptunaSearch


def build():
    pre = make_preprocessor(None)  # no scaling: trees split one feature at a time, so scale has no effect
    s = config.SEED
    # Regularise the single tree: limit depth, require bigger leaves, prune weak branches (ccp_alpha)
    tuned = OptunaSearch(
        make_pipeline(pre, DecisionTreeClassifier(random_state=s)),
        {
            "decisiontreeclassifier__max_depth": IntDistribution(3, 30),
            "decisiontreeclassifier__min_samples_leaf": IntDistribution(1, 500, log=True),
            "decisiontreeclassifier__criterion": ["gini", "entropy"],
            "decisiontreeclassifier__ccp_alpha": FloatDistribution(1e-7, 1e-2, log=True),
        },
    )
    # Bagging ensemble: 200 trees, each on a bootstrap sample and a random subset of features per split, averaged.
    # Tuned over the same kind of settings as the single tree, plus how many features each split may try.
    forest = OptunaSearch(
        make_pipeline(pre, RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)),
        {
            "randomforestclassifier__max_depth": [8, 12, 16, 24, None],
            "randomforestclassifier__min_samples_leaf": IntDistribution(1, 100, log=True),
            "randomforestclassifier__max_features": FloatDistribution(0.1, 0.8),
        },
        n_trials=config.TUNE_TRIALS_ENSEMBLE,
    )
    return {
        # Default tree grows until every leaf is pure, so it memorises the training sessions
        "base": make_pipeline(pre, DecisionTreeClassifier(random_state=s)),
        "tuned": tuned,
        "ensemble": forest,
    }
