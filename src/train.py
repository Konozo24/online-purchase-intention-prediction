"""Fit every model on the same split and print one results table. Usage: python -m src.train [m1|m2|m3|m4]"""
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedShuffleSplit, TunedThresholdClassifierCV, train_test_split

from src import config
from src.data import split
from src.features import build_features, make_preprocessor
from models import m1_knn, m2_svm, m3_mlp, m4_trees

WORKSTREAMS = {"m1": m1_knn, "m2": m2_svm, "m3": m3_mlp, "m4": m4_trees}


def business_cost(y_true, y_pred):
    """Total cost of the mistakes: missed buyers are C_FN times worse than false alarms (C_FP)."""
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return config.C_FN * fn + config.C_FP * fp


def with_tuned_threshold(model):
    """Wrap a model so it flags 'buyer' at the cost-minimising threshold instead of the default 0.5.

    The best cut-off depends on the buyer rate and on C_FN:C_FP, so it is rarely 0.5. This is also how the ~15%
    buyer rate is handled: no resampling or class weights, which would distort the predicted probabilities. The model is fit on 70% of all
    sessions and the threshold chosen on a stratified VAL_SIZE of the training rows (15% of all sessions). No refit, so
    the threshold is applied to exactly the model it was tuned for.
    """
    val_split = StratifiedShuffleSplit(1, test_size=config.VAL_SIZE, random_state=config.SEED)
    return TunedThresholdClassifierCV(model, scoring=make_scorer(business_cost, greater_is_better=False),
                                      cv=val_split, refit=False)


def score(model, X, y):
    pred = model.predict(X)
    s = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X)
    return {"acc": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred), "auc": roc_auc_score(y, s),
            "pr_auc": average_precision_score(y, s), "cost": business_cost(y, pred),
            "threshold": model.best_threshold_}


def run(X_tr, X_te, y_tr, y_te, only=None, save_dir=None):
    rows = []
    for ws, mod in WORKSTREAMS.items():
        if only and ws != only:
            continue
        Xw, yw = X_tr, y_tr
        cap = getattr(mod, "MAX_ROWS", None)
        if cap and len(X_tr) > cap:
            Xw, _, yw, _ = train_test_split(X_tr, y_tr, train_size=cap, stratify=y_tr, random_state=config.SEED)
        for tier, model in mod.build(make_preprocessor()).items():
            t = time.time()
            model = with_tuned_threshold(model).fit(Xw, yw)
            if save_dir:
                joblib.dump(model, Path(save_dir) / f"{ws}_{tier}.joblib")  # the Streamlit app loads these
            rows.append({"model": f"{ws}_{tier}", **score(model, X_te, y_te), "fit_s": time.time() - t})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows).set_index("model").round(4)


if __name__ == "__main__":
    # Use the importable module's run(), so saved models reference src.train.business_cost and app.py can load them
    from src.train import run
    config.SAVED_DIR.mkdir(parents=True, exist_ok=True)
    res = run(*split(*build_features()), only=sys.argv[1] if len(sys.argv) > 1 else None, save_dir=config.SAVED_DIR)
    print(res)
    res.to_csv("results.csv")
