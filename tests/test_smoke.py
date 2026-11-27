import numpy as np
import pandas as pd

from src import config
from src.data import split
from src.features import CODE_COLUMNS, FEATURES, build_features
from src.train import run


def test_all_models_fit_and_score():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({k: rng.normal(size=n) for k in "abcdefgh"})  # >=10 features after encoding
    X["cat"] = rng.choice(["x", "y", "z"], n)
    y = pd.Series((X.a + rng.normal(scale=0.5, size=n) > 1.0).astype(int))  # ~15% positives, like the buyer rate
    res = run(X[:240], X[240:], y[:240], y[240:])
    assert len(res) == 14 and res.auc.notna().all()  # no quality bar: early-stopped MLP is noise on 240 rows


def test_features_are_complete_and_split_is_stratified():
    X, y = build_features()
    assert list(X.columns) == FEATURES and config.TARGET not in X and len(X) == config.SAMPLE_ROWS
    assert X.notna().all().all() and set(y) == {0, 1}
    assert not any(pd.api.types.is_numeric_dtype(X[c]) for c in CODE_COLUMNS)  # IDs, not numbers
    X_tr, X_te, y_tr, y_te = split(X, y)
    assert not set(X_tr.index) & set(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.002
