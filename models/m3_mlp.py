from scipy.stats import loguniform
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import make_preprocessor
from src.tuning import SampledCV

# Network depth/width, L2 penalty (alpha) and step size; alpha and step size sampled on a log scale
MLP_SPACE = {
    "hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128, 64)],
    "alpha": loguniform(1e-6, 1e-1), 
    "learning_rate_init": loguniform(1e-4, 1e-2),
}

def mlp(seed=config.SEED, **kwargs):
    """MLP that holds back 10% of its training rows and stops once their score stops improving."""
    return MLPClassifier(max_iter=200, early_stopping=True, random_state=seed, **kwargs)

def _prefixed(prefix, space):
    """Pipeline parameter names: 'mlpclassifier__alpha' means the alpha of the pipeline step called mlpclassifier."""
    return {f"{prefix}__{k}": v for k, v in space.items()}

def build():
    pre = make_preprocessor(StandardScaler())  # gradient descent trains better on similar scales
    pipe = make_pipeline(pre, mlp())

    random = RandomizedSearchCV(
        pipe,
        _prefixed("mlpclassifier", MLP_SPACE),
        n_iter=config.TUNE_TRIALS,  # 25, the same budget as the Optuna baseline
        scoring="average_precision",
        cv=SampledCV(),
        random_state=config.SEED,
    )

    # Deep (seed) ensemble: 5 MLPs trained on all rows, differing only in their random starting weights, probabilities
    # averaged. Each MLP ends in a different local minimum and makes partly different mistakes, so the average is
    # steadier than any one of them. Of the techniques compared (seeds, bootstrap bagging, random subspace, soft
    # voting and stacking of different architectures) it scored highest and was the cheapest: bagging gave each
    # member fewer unique rows without any overfitting to fix, random subspace hid PageValues from 2 of 5 members,
    # and voting/stacking matched it at 2-7x the training time.
    # Written as bagging without resampling (bootstrap=False, all rows and features) so one search tunes all 5
    # members together. Random search, with the Optuna baseline's ensemble budget (12 tries).
    seeds = BaggingClassifier(mlp(), n_estimators=5, bootstrap=False, random_state=config.SEED)
    ensemble = RandomizedSearchCV(
        make_pipeline(pre, seeds),
        _prefixed("baggingclassifier__estimator", MLP_SPACE),
        n_iter=config.TUNE_TRIALS_ENSEMBLE,
        scoring="average_precision",
        cv=SampledCV(),
        random_state=config.SEED,
    )

    return {
        "base": make_pipeline(pre, mlp(hidden_layer_sizes=(64,))),
        "tuned": random,
        "ensemble": ensemble,
    }