import numpy as np
import pandas as pd

from src import config
from src.data import split
from src.features import FEATURES, build_features
from src.evaluate import evaluate
from src.train import run


def test_all_models_fit_and_score(monkeypatch):
    monkeypatch.setattr(config, "TUNE_TRIALS", 2)  # only checks the code runs, not tuning quality
    monkeypatch.setattr(config, "TUNE_TRIALS_ENSEMBLE", 2)
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({k: rng.normal(size=n) for k in "abcdefgh"})  # >=10 features after encoding
    X["cat"] = rng.choice(["x", "y", "z"], n)
    y = pd.Series((X.a + rng.normal(scale=0.5, size=n) > 1.0).astype(int))  # ~15% positives, like the buyer rate
    res = run(X[:240], X[240:], y[:240], y[240:])
    assert len(res) == 13 and res.auc.notna().all()  # no quality bar: early-stopped MLP is noise on 240 rows


def test_optuna_baseline_fits_all_workstreams(monkeypatch):
    from models.optuna_all import BUILDS

    monkeypatch.setattr(config, "TUNE_TRIALS", 2)
    monkeypatch.setattr(config, "TUNE_TRIALS_ENSEMBLE", 2)
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({k: rng.normal(size=n) for k in "abcdefgh"})
    X["cat"] = rng.choice(["x", "y", "z"], n)
    y = pd.Series((X.a + rng.normal(scale=0.5, size=n) > 1.0).astype(int))
    res = run(X[:240], X[240:], y[:240], y[240:], builds=BUILDS, suffix="_optuna")
    assert len(res) == 8 and res.index.str.endswith("_optuna").all()


def test_features_are_complete_and_split_is_stratified():
    X, y = build_features()
    assert list(X.columns) == FEATURES and config.TARGET not in X and len(X) == config.SAMPLE_ROWS
    assert X.notna().all().all() and set(y) == {0, 1}
    X_tr, X_te, y_tr, y_te = split(X, y)
    assert not set(X_tr.index) & set(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.002


def test_evaluation_writes_tables_and_charts(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TUNE_TRIALS", 2)
    monkeypatch.setattr(config, "TUNE_TRIALS_ENSEMBLE", 2)
    X, y = build_features()
    X_tr, X_te, y_tr, y_te = split(X[:3000], y[:3000])
    run(X_tr, X_te, y_tr, y_te, save_dir=tmp_path)  # tiny models on the real features
    table = evaluate(save_dir=tmp_path, out=tmp_path / "out", n_boot=20)
    assert len(table) == 13 and (table.pr_auc_lo <= table.pr_auc_hi).all()
    for chart in ["comparison", "pr_curves", "confusion_matrices", "importance", "subgroups", "errors"]:
        assert (tmp_path / "out" / f"{chart}.png").exists()
