from optuna.distributions import FloatDistribution
from sklearn.ensemble import BaggingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features import make_preprocessor
from src.tuning import OptunaSearch

# Network depth/width, L2 penalty (alpha) and step size; alpha and step size sampled on a log scale
MLP_SPACE = {
    "hidden_layer_sizes": [(64,), (128, 64), (128, 64, 32), (256, 128, 64)],
    "alpha": FloatDistribution(1e-6, 1e-1, log=True),
    "learning_rate_init": FloatDistribution(1e-4, 1e-2, log=True),
}


def mlp(seed=config.SEED, **kwargs):
    """MLP that holds back 10% of its training rows and stops once their score stops improving."""
    return MLPClassifier(max_iter=200, early_stopping=True, random_state=seed, **kwargs)


def build():
    pre = make_preprocessor(StandardScaler())  # gradient descent trains better on similar scales
    tuned = OptunaSearch(make_pipeline(pre, mlp()), {f"mlpclassifier__{k}": v for k, v in MLP_SPACE.items()})
    # Seed ensemble: 5 MLPs trained on all rows, differing only in their random starting weights, probabilities
    # averaged. Written as bagging without resampling (bootstrap=False, all rows and features) so one search can
    # tune all 5 members together.
    seeds = BaggingClassifier(mlp(), n_estimators=5, bootstrap=False, random_state=config.SEED)
    ensemble = OptunaSearch(
        make_pipeline(pre, seeds),
        {f"baggingclassifier__estimator__{k}": v for k, v in MLP_SPACE.items()},
        n_trials=config.TUNE_TRIALS_ENSEMBLE,
    )
    return {"base": make_pipeline(pre, mlp(hidden_layer_sizes=(64,))), "tuned": tuned, "ensemble": ensemble}
