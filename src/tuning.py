"""Optuna hyperparameter search, shared by every workstream so each gets the same tuning budget.

Random search tries settings blindly; Optuna's TPE sampler learns from earlier trials which regions of the search
space score well and samples there more, so it needs fewer trials to find good settings for slow models.
"""

import numpy as np
import optuna
import pandas as pd
from optuna.distributions import FloatDistribution, IntDistribution
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.utils.metaestimators import available_if

from src import config

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _suggest(trial, name, space):
    """One value for `name`: a list is a choice between its items, a Float/IntDistribution a range."""
    if isinstance(space, FloatDistribution):
        return trial.suggest_float(name, space.low, space.high, log=space.log)
    if isinstance(space, IntDistribution):
        return trial.suggest_int(name, space.low, space.high, log=space.log)
    # Optuna only stores simple values, so pick an index (works for tuples such as hidden_layer_sizes too)
    return space[trial.suggest_categorical(name, list(range(len(space))))]


class SampledCV:
    """Cross-validation splitter for scikit-learn's own searches (GridSearchCV, RandomizedSearchCV ...).

    Scores every candidate with 3-fold stratified CV on the same stratified sample of at most TUNE_ROWS rows (and
    the same folds) as OptunaSearch, so other tuning methods get an equal budget. The search still refits the best
    settings on all rows.
    """

    def __init__(self, n_splits=3):
        self.n_splits = n_splits

    def split(self, X, y, groups=None):
        idx, y = np.arange(len(X)), np.asarray(y)
        if len(X) > config.TUNE_ROWS:
            idx, _ = train_test_split(idx, train_size=config.TUNE_ROWS, stratify=y, random_state=config.SEED)
        folds = StratifiedKFold(self.n_splits, shuffle=True, random_state=config.SEED)
        for tr, te in folds.split(idx, y[idx]):
            yield idx[tr], idx[te]

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


class OptunaSearch(ClassifierMixin, BaseEstimator):  # mixin first, so scikit-learn treats it as a classifier
    """Tune `estimator` over `space` with Optuna, then refit the best settings on all the rows it is given.

    Every trial is scored by `scoring` (PR-AUC) with 3-fold stratified cross-validation on a stratified sample of
    at most TUNE_ROWS rows, so all workstreams get the same budget. `n_trials` defaults to config.TUNE_TRIALS.
    """

    def __init__(self, estimator, space, n_trials=None, scoring="average_precision"):
        self.estimator = estimator
        self.space = space
        self.n_trials = n_trials
        self.scoring = scoring

    def fit(self, X, y):
        Xs, ys = X, y
        if len(X) > config.TUNE_ROWS:
            Xs, _, ys, _ = train_test_split(X, y, train_size=config.TUNE_ROWS, stratify=y, random_state=config.SEED)
        folds = StratifiedKFold(3, shuffle=True, random_state=config.SEED)

        def objective(trial):
            params = {name: _suggest(trial, name, space) for name, space in self.space.items()}
            model = clone(self.estimator).set_params(**params)
            return cross_val_score(model, Xs, ys, cv=folds, scoring=self.scoring).mean()

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.SEED))
        study.optimize(objective, n_trials=self.n_trials or config.TUNE_TRIALS)
        # Translate the stored indices back into the real values
        trial = study.best_trial
        self.best_params_ = {name: _suggest(trial, name, space) for name, space in self.space.items()}
        self.best_score_ = study.best_value
        self.trials_ = pd.DataFrame(  # one row per trial, for tuning charts in the report
            [{"score": t.value, **{n: _suggest(t, n, s) for n, s in self.space.items()}} for t in study.trials]
        )
        self.best_estimator_ = clone(self.estimator).set_params(**self.best_params_).fit(X, y)
        self.classes_ = self.best_estimator_.classes_
        return self

    def predict(self, X):
        return self.best_estimator_.predict(X)

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        return self.best_estimator_.predict_proba(X)

    @available_if(lambda self: hasattr(self.estimator, "decision_function"))
    def decision_function(self, X):
        return self.best_estimator_.decision_function(X)
