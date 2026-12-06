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
from sklearn.model_selection import StratifiedShuffleSplit, TunedThresholdClassifierCV, train_test_split

from src import config
from src.data import split
from src.features import build_features
from models import m1_knn, m2_svm, m3_mlp, m4_trees

WORKSTREAMS = {"m1": m1_knn, "m2": m2_svm, "m3": m3_mlp, "m4": m4_trees}


def business_cost(y_true, y_pred):
    """Total cost of the mistakes: missed buyers are C_FN times worse than false alarms (C_FP)."""
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return config.C_FN * fn + config.C_FP * fp


def with_tuned_threshold(model, objective="cost"):
    """Wrap a model so it flags 'buyer' at the selected threshold objective instead of the default 0.5.

    The best cut-off depends on the buyer rate and on C_FN:C_FP, so it is rarely 0.5. This is also how the ~15%
    buyer rate is handled: no resampling or class weights, which would distort the predicted probabilities.
    The model is fit on 70% of all sessions and the threshold chosen on a stratified VAL_SIZE of the training rows
    (15% of all sessions). No refit, so the threshold is applied to exactly the model it was tuned for.
    """
    val_split = StratifiedShuffleSplit(n_splits=1, test_size=config.VAL_SIZE, random_state=config.SEED)
    if objective == "accuracy":
        threshold_scoring = "accuracy"
        thresholds = 200
    else:
        threshold_scoring = make_scorer(business_cost, greater_is_better=False)
        thresholds = 100
    return TunedThresholdClassifierCV(
        estimator=model, scoring=threshold_scoring, cv=val_split, refit=False, thresholds=thresholds
    )


def score(model, X, y):
    pred = model.predict(X)
    s = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)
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


def run(X_tr, X_te, y_tr, y_te, only=None, save_dir=None, tier=None, builds=None, suffix="", objective="cost"):
    """Fit and score the models of workstream `only` (all if None), optionally just one `tier`.

    `builds` swaps in other model definitions per workstream (e.g. the shared Optuna baseline) and `suffix` is
    appended to their names; the row cap still comes from the workstream's own module.
    """
    custom_builds = builds is not None
    builds = builds or {ws: mod.build for ws, mod in WORKSTREAMS.items()}
    rows = []

    for ws, build in builds.items():
        if only and ws != only:
            continue

        mod = WORKSTREAMS[ws] 

        if ( ws == "m2" and objective == "accuracy" and not custom_builds ):
            models = build(scoring="accuracy")
        else:
            models = build()

        if tier and tier not in models:
            raise SystemExit(
                f"{ws} has no '{tier}' tier. "
                f"Choose from: {', '.join(models)}"
            )

        Xw, yw = X_tr, y_tr
        cap = getattr(mod, "MAX_ROWS", None)
        if cap and len(X_tr) > cap:
            Xw, _, yw, _ = train_test_split(X_tr, y_tr, train_size=cap, stratify=y_tr, random_state=config.SEED)
        for name, model in models.items():
            if tier and name != tier:
                continue
            t = time.time()
            model = with_tuned_threshold(model, objective=objective).fit(Xw, yw)
            label = f"{ws}_{name}{suffix}"
            if save_dir:
                joblib.dump(model, Path(save_dir) / f"{label}.joblib", compress=3)  # compressed: GitHub rejects files over 100 MB
            rows.append({"model": label, **score(model, X_te, y_te), "fit_s": time.time() - t})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows).set_index("model").round(4)


def save_results(res, path):
    """Replace this run's rows in the CSV at `path` and keep the rest (e.g. tiers not retrained)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        res = pd.concat([pd.read_csv(path, index_col="model").drop(res.index, errors="ignore"), res])
    res.sort_index().to_csv(path)


if __name__ == "__main__":
    # Use the importable module's run(), so saved models reference src.train.business_cost and app.py can load them
    from src.train import run, save_results

    parser = argparse.ArgumentParser(description="Train models and record their test scores in results/.")
    parser.add_argument("workstream", nargs="?", choices=WORKSTREAMS, help="train one workstream only")
    parser.add_argument("tier", nargs="?", help="train one tier only, e.g. base, tuned, ensemble")
    parser.add_argument("--objective",choices=["cost", "accuracy"],default="cost",help="Select threshold optimization objective")
    args = parser.parse_args()
    if args.objective == "accuracy" and args.workstream != "m2":
        parser.error("Accuracy mode is only available for m2.")

    # Separate accuracy models from shared models
    if args.objective == "accuracy":
        save_dir = config.SAVED_DIR.parent / "saved_accuracy"
    else:
        save_dir = config.SAVED_DIR

    save_dir.mkdir(parents=True, exist_ok=True)

    res = run(
        *split(*build_features()),
        only=args.workstream,
        tier=args.tier,
        save_dir=save_dir,
        objective=args.objective
    )

    print(res.to_string())

    for ws, rows in res.groupby(res.index.str.split("_").str[0]):
        filename = WORKSTREAMS[ws].__name__.split(".")[-1]
        path = config.RESULTS_DIR / f"{filename}.csv"
        save_results(rows, path)
        print(f"Updated {path}")
