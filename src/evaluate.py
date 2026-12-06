"""Evaluate every saved model on the held-out test set and write tables + charts to reports/evaluation/.

    python -m src.evaluate        (after python -m src.train)

Covers: bootstrap confidence intervals, train-vs-test gap, results by subgroup, error analysis, permutation feature
importance, SHAP values (MLP and tree ensembles), and charts (comparison, precision-recall curves, confusion
matrices, importance, subgroups, errors).
Each workstream's final model is its tuned ensemble; subgroup, error and importance analyses use those four.
"""

import argparse
import hashlib
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve
from sklearn.model_selection import StratifiedShuffleSplit

from src import config
from src.data import split, stratified_sample
from src.features import FEATURES, build_features
from src.train import model_scores, score

OUT_DIR = Path("reports/evaluation")
NAMES = {"m1": "kNN", "m2": "SVM", "m3": "MLP", "m4": "Trees"}
# Validated categorical palette (fixed order, one colour per workstream); labels/legends always carry identity too
COLORS = {"m1": "#257de0", "m2": "#f47230", "m3": "#00b894", "m4": "#f2a600"}
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
plt.rcParams.update(
    {
        "figure.dpi": 120,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "font.size": 9,
    }
)


def load_models(save_dir):
    """Saved models that were trained on the current feature set, by name; stale ones are skipped with a note."""
    models = {}
    for path in sorted(Path(save_dir).glob("*.joblib")):
        try:
            model = joblib.load(path)
        except Exception as e:  # a corrupt file or one saved by another scikit-learn version: skip, don't crash
            print(f"skipping {path.stem}: could not load ({type(e).__name__}: {e}), retrain it")
            continue
        fitted = getattr(model, "estimator_", model)  # the pipeline inside the threshold wrapper
        if list(getattr(fitted, "feature_names_in_", FEATURES)) != FEATURES:
            print(f"skipping {path.stem}: trained on a different feature set, retrain it")
            continue
        models[path.stem] = model
    if not models:
        raise SystemExit(f"No usable models in {save_dir}. Run `python -m src.train` first.")
    return models


def bootstrap(y, s, pred, n_boot, seed=config.SEED):
    """95% intervals from resampling the test sessions with replacement `n_boot` times."""
    rng = np.random.default_rng(seed)
    y, s, pred = np.asarray(y), np.asarray(s), np.asarray(pred)
    stats = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        yb, pb = y[i], pred[i]
        tp, fp, fn = (pb & yb).sum(), (pb & ~yb).sum(), (~pb & yb).sum()
        stats.append(
            {
                "pr_auc": average_precision_score(yb, s[i]),
                "cost": config.C_FN * fn + config.C_FP * fp,
                "recall": tp / max(tp + fn, 1),
                "precision": tp / max(tp + fp, 1),
            }
        )
    stats = pd.DataFrame(stats)
    return {f"{m}_{q}": stats[m].quantile(p) for m in stats for q, p in [("lo", 0.025), ("hi", 0.975)]}


def fit_rows(X_tr, y_tr):
    """The rows the models were actually fit on: training rows minus the validation split (as in src/train.py)."""
    fit_idx, _ = next(StratifiedShuffleSplit(1, test_size=config.VAL_SIZE, random_state=config.SEED).split(X_tr, y_tr))
    return X_tr.iloc[fit_idx], y_tr.iloc[fit_idx]


def session_groups(X):
    """(segment, group, row mask) for every session group used in the subgroup analysis."""
    segments = {
        "Visitor type": X.VisitorType.str.replace("_", " "),
        "Page value": np.where(X.PageValues > 0, "PageValues > 0", "PageValues = 0"),
        "Weekend": np.where(X.Weekend == 1, "Weekend", "Weekday"),
        "Month": X.Month,
    }
    for segment, groups in segments.items():
        groups = np.asarray(groups)
        for group in pd.unique(groups):
            yield segment, group, groups == group


def group_metrics(y, pred, s):
    """Scores within one session group; NaN where the group has no buyers or no offers to measure them on."""
    buyers, offers = np.asarray(y) == 1, np.asarray(pred) == 1
    has_buyers, has_others = buyers.any(), (~buyers).any()
    return {
        "sessions": len(buyers),
        "buyer_rate": buyers.mean(),
        "pr_auc": average_precision_score(buyers, s) if has_buyers and has_others else np.nan,
        "recall": offers[buyers].mean() if has_buyers else np.nan,
        "precision": buyers[offers].mean() if offers.any() else np.nan,
        "missed_buyer_rate": (~offers[buyers]).mean() if has_buyers else np.nan,
        "wasted_offer_rate": offers[~buyers].mean() if has_others else np.nan,
    }


def metrics_table(models, X_tr, y_tr, X_te, y_te, n_boot):
    """Test metrics with bootstrap intervals and the train-test PR-AUC gap per model, plus each model's test scores."""
    Xf, yf = fit_rows(X_tr, y_tr)
    Xf, yf = Xf.iloc[:20_000], yf.iloc[:20_000]  # the fit rows are already shuffled; 20k is plenty for a gap
    rows, curves = [], {}
    for name, model in models.items():
        ws = name.split("_")[0]
        s_te = model_scores(model, X_te)
        pred = model.predict(X_te).astype(bool)
        train_pr = average_precision_score(yf, model_scores(model, Xf))
        rows.append(
            {
                "model": name,
                "workstream": NAMES.get(ws, ws),
                **score(model, X_te, y_te),
                **bootstrap(y_te.to_numpy().astype(bool), s_te, pred, n_boot),
                "train_pr_auc": train_pr,
                "overfit_gap": train_pr - average_precision_score(y_te, s_te),
            }
        )
        curves[name] = s_te
        print(f"scored {name}", flush=True)
    return pd.DataFrame(rows).set_index("model").round(4), curves


def subgroup_table(final, curves, X_te, y_te):
    """group_metrics of every final model in every session group."""
    y = y_te.to_numpy()
    groups = list(session_groups(X_te))
    rows = []
    for name, model in final.items():
        pred = model.predict(X_te)
        rows += [
            {"model": name, "segment": seg, "group": group, **group_metrics(y[m], pred[m], curves[name][m])}
            for seg, group, m in groups
        ]
    return pd.DataFrame(rows).round(4)


def error_profiles(final, X_te, y_te):
    """Median of the main session features for each outcome type: what do missed buyers and wasted offers look like?"""
    cols = ["PageValues", "BounceRates", "ExitRates", "ProductRelated", "ProductRelated_Duration", "SpecialDay"]
    rows = []
    for name, model in final.items():
        pred = model.predict(X_te)
        kinds = {
            "Caught buyer (TP)": (y_te == 1) & (pred == 1),
            "Missed buyer (FN)": (y_te == 1) & (pred == 0),
            "Wasted offer (FP)": (y_te == 0) & (pred == 1),
            "Correctly skipped (TN)": (y_te == 0) & (pred == 0),
        }
        for kind, m in kinds.items():
            rows.append({"model": name, "outcome": kind, "sessions": int(m.sum()), **X_te.loc[m, cols].median()})
    return pd.DataFrame(rows).round(4)


def importance_table(final, X_te, y_te, rows=5_000, repeats=3):
    """Permutation importance: drop in test PR-AUC when one feature's values are shuffled."""
    Xs, ys = stratified_sample(X_te, y_te, rows)
    out = []
    for name, model in final.items():
        r = permutation_importance(
            model, Xs, ys, scoring="average_precision", n_repeats=repeats, random_state=config.SEED
        )
        out += [
            {"model": name, "feature": f, "importance": m, "std": sd}
            for f, m, sd in zip(Xs.columns, r.importances_mean, r.importances_std)
        ]
        print(f"importance {name}", flush=True)
    return pd.DataFrame(out).round(5)


# kNN and SVM are left out: SHAP needs about 4,000 predictions per explained session, hours for those ensembles
SHAP_MODELS = ("m3_ensemble", "m4_ensemble")


def shap_table(final, X_tr, X_te, rows=300, background=100):
    """SHAP values: how much each feature pushes one session's buying probability up or down from the average
    prediction. Model-agnostic permutation method, so both families are explained the same way. The values of a
    session add up exactly to its prediction minus the average."""
    # SHAP's masker only takes numbers, so the text columns go in as codes and are decoded before predicting
    cats = {c: sorted(X_tr[c].unique()) for c in X_tr.columns if not pd.api.types.is_numeric_dtype(X_tr[c])}

    def encode(X):
        return X.assign(**{c: X[c].map({v: i for i, v in enumerate(vals)}) for c, vals in cats.items()}).to_numpy(float)

    def decode(a):
        X = pd.DataFrame(a, columns=X_te.columns)
        for c, vals in cats.items():
            X[c] = np.asarray(vals, dtype=object)[X[c].astype(int)]
        return X.astype(X_te.dtypes)

    bg = encode(X_tr.sample(background, random_state=config.SEED))
    Xs = X_te.sample(rows, random_state=config.SEED).reset_index(drop=True)
    long = lambda df, col: df.melt(var_name="feature", value_name=col, ignore_index=False).reset_index(names="session")  # noqa: E731
    # Colour of each dot: where the session's value ranks among the explained sessions (0 low, 1 high; none for text)
    info = long(Xs.astype(str), "value").merge(
        long(Xs.drop(columns=list(cats)).rank(pct=True), "level"), how="left", on=["session", "feature"]
    )
    out = []
    for name in SHAP_MODELS:
        if name not in final:
            continue
        model = final[name]
        explainer = shap.PermutationExplainer(
            lambda a: model.predict_proba(decode(a))[:, 1], shap.maskers.Independent(bg, max_samples=background)
        )
        values = pd.DataFrame(explainer(encode(Xs), silent=True).values, columns=Xs.columns)
        out.append(long(values, "shap").merge(info, on=["session", "feature"]).assign(model=name))
        print(f"shap {name}", flush=True)
    return pd.concat(out) if out else pd.DataFrame()


# ---------- charts ----------


def chart_comparison(table, out):
    t = table.sort_values("pr_auc")
    colors = [COLORS.get(m.split("_")[0], MUTED) for m in t.index]
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.32 * len(t) + 1.4), sharey=True)
    for ax, metric, label in [
        (axes[0], "pr_auc", "PR-AUC (higher is better)"),
        (axes[1], "cost", "Cost (lower is better)"),
    ]:
        err = [t[metric] - t[f"{metric}_lo"], t[f"{metric}_hi"] - t[metric]]
        ax.barh(t.index, t[metric], color=colors, height=0.6, xerr=err, ecolor=INK, capsize=2, error_kw={"lw": 0.8})
        for y, v in enumerate(t[metric]):
            ax.text(t[f"{metric}_hi"].iloc[y], y, f"  {v:.3f}" if metric == "pr_auc" else f"  {v:,.0f}", va="center")
        ax.set_title(label)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, t[f"{metric}_hi"].max() * 1.18)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()]
    fig.legend(handles, NAMES.values(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Test-set comparison, 95% bootstrap intervals", fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "comparison.png", bbox_inches="tight")
    plt.close(fig)


def chart_pr_curves(curves, final, y_te, out):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name in final:
        ws = name.split("_")[0]
        precision, recall, _ = precision_recall_curve(y_te, curves[name])
        ap = average_precision_score(y_te, curves[name])
        ax.plot(recall, precision, color=COLORS[ws], linewidth=2, label=f"{NAMES[ws]} ensemble (PR-AUC {ap:.3f})")
    ax.axhline(y_te.mean(), color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.35, y_te.mean() - 0.045, f"random guess ({y_te.mean():.1%} buyers)", color=MUTED)
    ax.set(xlabel="Recall (share of buyers caught)", ylabel="Precision (share of offers that reach buyers)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall curves, final models")
    ax.legend(frameon=False, loc="center left")
    fig.tight_layout()
    fig.savefig(out / "pr_curves.png")
    plt.close(fig)


def chart_confusion(final, X_te, y_te, out):
    fig, axes = plt.subplots(1, len(final), figsize=(3.2 * len(final), 3.2))
    for ax, (name, model) in zip(np.atleast_1d(axes), final.items()):
        cm = confusion_matrix(y_te, model.predict(X_te), labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
        for i in range(2):
            for j in range(2):
                ink = "white" if cm[i, j] > cm.max() / 2 else INK  # readable on the dark cells
                ax.text(j, i, f"{cm[i, j]:,}\n{cm[i, j] / cm.sum():.1%}", ha="center", va="center", color=ink)
        ax.set_xticks([0, 1], ["No offer", "Offer"])
        ax.set_yticks([0, 1], ["Did not buy", "Bought"])
        ax.set_xlabel("Predicted")
        ax.grid(False)
        ax.set_title(f"{NAMES[name.split('_')[0]]} ensemble")
    fig.suptitle("Confusion matrices on 30,000 test sessions", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png")
    plt.close(fig)


def chart_importance(imp, out, top=10):
    names = imp.model.unique()
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, name in zip(axes.flat, names):
        ws = name.split("_")[0]
        t = imp[imp.model == name].nlargest(top, "importance").iloc[::-1]
        ax.barh(t.feature, t.importance, xerr=t["std"], color=COLORS[ws], height=0.6, ecolor=INK, capsize=2)
        ax.set_title(f"{NAMES[ws]} ensemble")
        ax.set_xlabel("Drop in PR-AUC when shuffled")
        ax.grid(axis="y", visible=False)
    for ax in list(axes.flat)[len(names) :]:
        ax.set_visible(False)
    fig.suptitle(f"Permutation importance, top {top} features", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "importance.png")
    plt.close(fig)


def chart_subgroups(sub, metric, title, filename, out):
    segs = ["Visitor type", "Page value", "Weekend", "Month"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, seg in zip(axes.flat, segs):
        t = sub[sub.segment == seg]
        groups = list(dict.fromkeys(t.group))
        if seg == "Month":
            order = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            groups = [g for g in order if g in groups]
        for k, name in enumerate(t.model.unique()):
            ws = name.split("_")[0]
            vals = t[t.model == name].set_index("group").reindex(groups)[metric]
            offset = (k - 1.5) * 0.08
            ax.scatter(
                np.arange(len(groups)) + offset, vals, color=COLORS[ws], s=36, label=NAMES[ws], edgecolor="white"
            )
        ax.set_xticks(range(len(groups)), groups, rotation=30 if seg == "Month" else 0)
        ax.set_title(seg)
        if metric != "pr_auc":
            ax.yaxis.set_major_formatter(PercentFormatter(1))  # picks enough decimals for exact tick labels
    axes.flat[0].legend(frameon=False)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / filename)
    plt.close(fig)


def analyse_final_models(final, curves, X_tr, X_te, y_te, out):
    """Charts and tables for the final (ensemble) models: curves, confusion, subgroups, errors, importance, SHAP."""
    chart_pr_curves(curves, final, y_te, out)
    chart_confusion(final, X_te, y_te, out)

    sub = subgroup_table(final, curves, X_te, y_te)
    sub.to_csv(out / "subgroups.csv", index=False)
    chart_subgroups(sub, "pr_auc", "PR-AUC by session group", "subgroups.png", out)
    chart_subgroups(sub, "missed_buyer_rate", "Share of buyers missed, by session group", "errors.png", out)
    error_profiles(final, X_te, y_te).to_csv(out / "error_profiles.csv", index=False)

    imp = importance_table(final, X_te, y_te)
    imp.to_csv(out / "importance.csv", index=False)
    chart_importance(imp, out)
    shap_table(final, X_tr, X_te).round(5).to_csv(out / "shap.csv", index=False)


def evaluate(save_dir=config.SAVED_DIR, out=OUT_DIR, n_boot=1000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    X_tr, X_te, y_tr, y_te = split(*build_features())
    models = load_models(save_dir)
    final = {n: m for n, m in models.items() if n.endswith("_ensemble")}

    table, curves = metrics_table(models, X_tr, y_tr, X_te, y_te, n_boot)
    # Which file each row scored: the app compares contents, since file dates are reset by git clone and re-saves
    table["file_md5"] = [hashlib.md5((Path(save_dir) / f"{n}.joblib").read_bytes()).hexdigest() for n in table.index]
    table.to_csv(out / "metrics.csv")
    # Test scores and exact cut-offs, so the app draws cost and PR curves without predicting 30k sessions again
    np.savez_compressed(
        out / "test_scores.npz",
        y=y_te.to_numpy().astype(bool),
        **curves,
        **{f"cut_{n}": m.best_threshold_ for n, m in models.items()},
    )
    chart_comparison(table, out)
    if final:
        analyse_final_models(final, curves, X_tr, X_te, y_te, out)
    cols = ["pr_auc", "pr_auc_lo", "pr_auc_hi", "cost", "cost_lo", "cost_hi", "train_pr_auc", "overfit_gap"]
    print(table[cols].sort_values("pr_auc", ascending=False).to_string())
    print(f"Wrote tables and charts to {out}")
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate saved models on the test set.")
    parser.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for the 95%% intervals")
    evaluate(n_boot=parser.parse_args().bootstrap)
