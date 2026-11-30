from scipy.stats import loguniform, randint, uniform, zipfian
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.features import make_preprocessor
from src.tuning import SampledCV

TREE_SPACE = {
    "decisiontreeclassifier__max_depth": randint(3, 31),
    "decisiontreeclassifier__min_samples_leaf": zipfian(1, 500),
    "decisiontreeclassifier__criterion": ["gini", "entropy"],
    "decisiontreeclassifier__ccp_alpha": loguniform(1e-7, 1e-2)
}
FOREST_SPACE = {
    "randomforestclassifier__max_depth": [8, 12, 16, 24, None],
    "randomforestclassifier__min_samples_leaf": zipfian(1, 100),
    "randomforestclassifier__max_features": uniform(0.1, 0.7)
}

def random_search(model, space, n_iter):
    """Try n_iter random settings, scored like the Optuna baseline (same 30k sample, 3 folds, PR-AUC)."""
    return RandomizedSearchCV(
        model, space, n_iter=n_iter, scoring="average_precision", cv=SampledCV(), random_state=config.SEED
    )

def build():
    pre = make_preprocessor(None)  # no scaling: trees split one feature at a time, so scale has no effect
    s = config.SEED
    # Regularise the single tree: limit depth, require bigger leaves, prune weak branches (ccp_alpha)
    tuned = random_search(
        make_pipeline(pre, DecisionTreeClassifier(random_state=s)), TREE_SPACE, config.TUNE_TRIALS
    )
    # Bagging ensemble: 200 trees, each on a bootstrap sample and a random subset of features per split, averaged.
    # Tuned over the same kind of settings as the single tree, plus how many features each split may try.
    forest = random_search(
        make_pipeline(pre, RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=s)),
        FOREST_SPACE,
        config.TUNE_TRIALS_ENSEMBLE,
    )
    return {
        # Default tree grows until every leaf is pure, so it memorises the training sessions
        "base": make_pipeline(pre, DecisionTreeClassifier(random_state=s)),
        "tuned": tuned,
        "ensemble": forest,
    }