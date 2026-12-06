"""Fit models on the same split, save them and record their test scores in results/<workstream>.csv.

    python -m src.train                 every model of every workstream
    python -m src.train m1              all tiers of one workstream
    python -m src.train m4 ensemble     one tier only

Each workstream has its own CSV (results/m1_knn.csv ...) and a run only replaces the tiers it trained.
"""

import argparse
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit, TunedThresholdClassifierCV

from src import config
from src.data import split
from src.features import build_features
from models import m1_knn, m2_svm, m3_mlp, m4_trees

WORKSTREAMS = {"m1": m1_knn, "m2": m2_svm, "m3": m3_mlp, "m4": m4_trees}


def business_cost(y_true, y_pred):
    """Total cost of the mistakes: missed buyers are C_FN times worse than false alarms (C_FP)."""
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return config.C_FN * fn + config.C_FP * fp


def with_tuned_threshold(model):
    """Wrap a model so it flags 'buyer' at the cut-off with the lowest business cost instead of the default 0.5.

    The best cut-off depends on the buyer rate and on C_FN:C_FP, so it is rarely 0.5. This is also how the ~15%
    buyer rate is handled: no resampling, which would distort the predicted probabilities.
    The model is fit on 70% of all sessions and the threshold chosen on a stratified VAL_SIZE of the training rows
    (15% of all sessions). No refit, so the threshold is applied to exactly the model it was tuned for.
    """
    val_split = StratifiedShuffleSplit(n_splits=1, test_size=config.VAL_SIZE, random_state=config.SEED)
    return TunedThresholdClassifierCV(
        estimator=model,
        scoring=make_scorer(business_cost, greater_is_better=False),
        cv=val_split,
        refit=False,
        thresholds=100,
    )


def model_scores(model, X):
    """Probability of buying, or the decision score for models without probabilities."""
    return model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)


def score(model, X, y):
    """Test metrics of a fitted threshold-wrapped model."""
    pred = model.predict(X)
    s = model_scores(model, X)
    return {
        "acc": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "auc": roc_auc_score(y, s),
        "pr_auc": average_precision_score(y, s),
        "cost": business_cost(y, pred),
        "threshold": model.best_threshold_,
    }


def selected_models(builds, only=None, tier=None):
    """(workstream, tier, unfitted model) for every model to train, optionally one workstream and / or tier."""
    for ws, build in builds.items():
        if only and ws != only:
            continue
        models = build()
        if tier and tier not in models:
            raise SystemExit(f"{ws} has no '{tier}' tier. Choose from: {', '.join(models)}")
        for name, model in models.items():
            if not tier or name == tier:
                yield ws, name, model


def run(X_tr, X_te, y_tr, y_te, only=None, save_dir=None, tier=None, builds=None, suffix=""):
    """Fit, save and score the selected models; one row of test metrics per model.

    `builds` swaps in other model definitions per workstream (e.g. the shared Optuna baseline) and `suffix` is
    appended to their names.
    """
    builds = builds or {ws: mod.build for ws, mod in WORKSTREAMS.items()}
    rows = []
    for ws, name, model in selected_models(builds, only, tier):
        label = f"{ws}_{name}{suffix}"
        start = time.time()
        model = with_tuned_threshold(model).fit(X_tr, y_tr)
        if save_dir:
            joblib.dump(model, Path(save_dir) / f"{label}.joblib", compress=3)  # GitHub rejects files over 100 MB
        # fit_s includes saving and scoring, as in every results CSV so far, so old and new rows stay comparable
        rows.append({"model": label, **score(model, X_te, y_te), "fit_s": time.time() - start})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows).set_index("model").round(4)


def save_results(res, path):
    """Replace this run's rows in the CSV at `path` and keep the rest (e.g. tiers not retrained)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        res = pd.concat([pd.read_csv(path, index_col="model").drop(res.index, errors="ignore"), res])
    res.sort_index().to_csv(path)


def main():
    parser = argparse.ArgumentParser(description="Train models and record their test scores in results/.")
    parser.add_argument("workstream", nargs="?", choices=WORKSTREAMS, help="train one workstream only")
    parser.add_argument("tier", nargs="?", help="train one tier only, e.g. base, tuned, ensemble")
    args = parser.parse_args()

    config.SAVED_DIR.mkdir(parents=True, exist_ok=True)
    res = run(*split(*build_features()), only=args.workstream, tier=args.tier, save_dir=config.SAVED_DIR)
    print(res.to_string())

    for ws, rows in res.groupby(res.index.str.split("_").str[0]):
        path = config.RESULTS_DIR / f"{WORKSTREAMS[ws].__name__.split('.')[-1]}.csv"  # e.g. results/m1_knn.csv
        save_results(rows, path)
        print(f"Updated {path}")


if __name__ == "__main__":
    # Run the importable module's code, so saved models reference src.train.business_cost (not __main__) and the
    # app can load them
    from src.train import main

    main()
