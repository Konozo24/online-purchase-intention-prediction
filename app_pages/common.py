"""Cached loaders and labels shared by the app pages (not a page itself)."""

import joblib
import pandas as pd
import streamlit as st

from src import config
from src.data import split
from src.features import build_features
from src.train import WORKSTREAMS

FAMILIES = {"m1": "kNN", "m2": "SVM", "m3": "Neural network", "m4": "Decision trees"}


@st.cache_data(show_spinner="Loading sessions...")
def load_data():
    """The 200k sample every model trains on, plus its train / test split (same seed as src/train.py)."""
    X, y = build_features()
    X_tr, X_te, y_tr, y_te = split(X, y)
    return X, y, len(X_tr), X_te.reset_index(drop=True), y_te.reset_index(drop=True)


@st.cache_resource(show_spinner="Loading model...", max_entries=6)
def _load_model_cached(path, modified_time):
    return joblib.load(path)


def load_model(name):
    path = config.SAVED_DIR / f"{name}.joblib"
    return _load_model_cached(str(path), path.stat().st_mtime_ns)


def saved_models():
    return sorted(p.stem for p in config.SAVED_DIR.glob("*.joblib"))


def model_label(name):
    family, tier = name.split("_", 1)
    return f"{FAMILIES.get(family, family)} · {tier.replace('_', ' ')}"


@st.cache_data
def _load_results_cached(ws, files):
    """Test scores of one workstream: its own tiers plus its rows of the shared Optuna baseline."""
    paths = [config.RESULTS_DIR / f"{WORKSTREAMS[ws].__name__.split('.')[-1]}.csv", config.OPTUNA_RESULTS_CSV]
    frames = [pd.read_csv(p, index_col="model") for p in paths if p.exists()]
    if not frames:
        return pd.DataFrame()
    res = pd.concat(frames)
    res = res[res.index.str.startswith(f"{ws}_")]
    order = ["base", "tuned", "ensemble", "tuned_optuna", "ensemble_optuna"]
    rank = {f"{ws}_{t}": i for i, t in enumerate(order)}
    return res.loc[sorted(res.index, key=lambda n: rank.get(n, len(order)))]


def load_results(ws):

    filename = WORKSTREAMS[ws].__name__.split(".")[-1]

    paths = [config.RESULTS_DIR / f"{filename}.csv", config.OPTUNA_RESULTS_CSV]

    # The files' modification times are part of the cache key, so a retrained workstream shows its new scores
    files = tuple((str(path), path.stat().st_mtime_ns) for path in paths if path.exists())
    return _load_results_cached(ws, files)


def best_models():
    """Each member's best own tier (base / tuned / ensemble, not the shared Optuna baseline), by lowest test cost
    (5 x missed buyers + wasted offers, the project's decision metric). Only models that are saved locally."""
    saved = set(saved_models())
    best = []
    for ws in WORKSTREAMS:
        res = load_results(ws)
        own = res[~res.index.str.endswith("_optuna") & res.index.isin(saved)] if not res.empty else res
        if not own.empty:
            best.append(own.cost.idxmin())
    return best
