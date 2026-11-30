from optuna.distributions import FloatDistribution
from scipy.stats import loguniform
from sklearn.ensemble import BaggingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import make_preprocessor
from src.tuning import OptunaSearch, SampledCV
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

# Network depth/width, L2 penalty (alpha) and step size; alpha and step size sampled on a log scale
MLP_SPACE = {
    "hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128, 64)],
    "alpha": FloatDistribution(1e-6, 1e-1, log=True),
    "learning_rate_init": FloatDistribution(1e-4, 1e-2, log=True),
}

# Random search: the same ranges, sampled blindly; scipy's loguniform is the log-scale equivalent
RANDOM_SPACE = {
    "hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128, 64)],
    "alpha": loguniform(1e-6, 1e-1),
    "learning_rate_init": loguniform(1e-4, 1e-2),
}

# Grid search: every combination of a few values from the same ranges. 3 x 3 x 3 = 27 tries, close to the 25 of the
# other two methods, so the grid can only afford 3 of the 4 layer shapes and 3 values per range: the coarseness of a
# grid on a fixed budget is exactly what this comparison shows.
GRID = {
    "hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128, 64)],
    "alpha": [1e-5, 1e-3, 1e-1],
    "learning_rate_init": [1e-4, 1e-3, 1e-2],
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
    tuned = OptunaSearch(pipe, {f"mlpclassifier__{k}": v for k, v in MLP_SPACE.items()})
    grid = GridSearchCV(pipe, _prefixed("mlpclassifier", GRID), scoring="average_precision", cv=SampledCV())
    random = RandomizedSearchCV(
        pipe,
        _prefixed("mlpclassifier", RANDOM_SPACE),
        n_iter=config.TUNE_TRIALS,
        scoring="average_precision",
        cv=SampledCV(),
        random_state=config.SEED,
    )
    # Seed ensemble: 5 MLPs trained on all rows, differing only in their random starting weights, probabilities
    # averaged. Written as bagging without resampling (bootstrap=False, all rows and features) so one search can
    # tune all 5 members together.
    seeds = BaggingClassifier(mlp(), n_estimators=5, bootstrap=False, random_state=config.SEED)
    ensemble = OptunaSearch(
        make_pipeline(pre, seeds),
        {f"baggingclassifier__estimator__{k}": v for k, v in MLP_SPACE.items()},
        n_trials=config.TUNE_TRIALS_ENSEMBLE,
    )
    return {
        "base": make_pipeline(pre, mlp(hidden_layer_sizes=(64,))),
        "tuned_grid": grid,
        "tuned_random": random,
        "tuned": tuned,
        "ensemble": ensemble,
    }
