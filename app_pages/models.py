"""Page 3: how each workstream's models are built and tuned, and how they score on the test set."""

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from app_pages.common import FAMILIES, load_data, load_model, load_results, model_label, report, saved_scores
from models import m1_knn, m2_svm
from src import config
from sklearn.metrics import precision_recall_curve

from src.evaluate import SHAP_MODELS, model_scores

TIERS = {"tuned": "Single model", "ensemble": "Ensemble"}
SEARCHES = {"OptunaSearch": "Optuna (TPE)", "GridSearchCV": "Grid search", "RandomizedSearchCV": "Random search"}

# Factual description of each workstream's code; filled in per workstream
DESCRIPTIONS = {
    "m1": {
        "model": "kNN",
        "scaler": "StandardScaler",
        "tiers": pd.DataFrame(
            [
                ["base", "k = 5, uniform weights", "none (scikit-learn defaults)", "1"],
                [
                    "tuned",
                    "single kNN",
                    f"Random search: k from 3 to 301, weights in {m1_knn.WEIGHTS}",
                    str(config.TUNE_TRIALS),
                ],
                [
                    "ensemble",
                    "10 kNNs, each on a random share of the features (random subspace), probabilities averaged",
                    "Random search: k, weights, share of features (0.3 to 1.0)",
                    str(config.TUNE_TRIALS_ENSEMBLE),
                ],
                ["tuned_optuna", "single kNN", "Optuna: k from 3 to 301 (log scale), weights", str(config.TUNE_TRIALS)],
                [
                    "ensemble_optuna",
                    "same as ensemble",
                    "Optuna: k, weights, share of features",
                    str(config.TUNE_TRIALS_ENSEMBLE),
                ],
            ],
            columns=["Tier", "Model", "Tuning", "Settings tried"],
        ),
    },
}

# SVM training description
DESCRIPTIONS["m2"] = {
    "model": "SVM (Nyström RBF approximation + LinearSVC)",
    "scaler": "StandardScaler",

    "cutoff": "Pick the cut-off with the lowest business cost",

    "caption": (
        "Nyström kernel approximation with 300 components is used "
        "to approximate the RBF kernel, allowing LinearSVC to train "
        "efficiently on the full shared fitting split. "
        "Probability estimates are obtained using sigmoid calibration. "
        "The SVM's own searches score settings by average precision "
        "(PR-AUC) and select the lowest-cost decision threshold "
        "using validation data. "
        "All hyperparameter searches use 3-fold cross-validation."
    ),

    "tiers": pd.DataFrame(
        [
            [
                "base",
                "Nyström RBF approximation + calibrated LinearSVC",
                "No hyperparameter search (C = 1, "
                "300 Nyström components)",
                "1",
            ],
            [
                "tuned",
                "Nyström RBF approximation + calibrated LinearSVC",
                "Random search, scored by average precision: "
                "C 0.01 to 100, gamma 0.0001 to 1 (log scale)",
                str(config.TUNE_TRIALS),
            ],
            [
                "ensemble",
                "3 or 5 calibrated LinearSVC members using "
                "Nyström RBF features, probabilities averaged",
                "Random search, scored by average precision: "
                "C, gamma, number of SVMs, "
                "share of rows (50%, 70% or 90%), "
                "with or without replacement",
                str(config.TUNE_TRIALS_ENSEMBLE),
            ],
            [
                "tuned_optuna",
                "single RBF SVM",
                "Optuna, scored by PR-AUC: C, gamma (log scale)",
                str(config.TUNE_TRIALS),
            ],
            [
                "ensemble_optuna",
                "5 calibrated RBF SVMs, each on a random "
                "half of the rows, probabilities averaged",
                "Optuna, scored by PR-AUC: C, gamma",
                str(config.TUNE_TRIALS_ENSEMBLE),
            ],
        ],
        columns=["Tier", "Model", "Tuning", "Settings tried"],
    ),
}


DESCRIPTIONS["m3"] = {
    "model": "MLP (multi-layer perceptron)",
    "scaler": "StandardScaler",
    "tiers": pd.DataFrame(
        [
            [
                "base",
                "one hidden layer of 64 neurons; stops early when 10% held-back rows stop improving",
                "none (scikit-learn defaults)",
                "1",
            ],
            [
                "tuned",
                "single MLP with early stopping",
                "Random search: layers (64) to (256, 128, 64), L2 penalty alpha 1e-6 to 0.1, learning rate "
                "1e-4 to 0.01 (log scale)",
                str(config.TUNE_TRIALS),
            ],
            [
                "ensemble",
                "5 MLPs on all rows, differing only in their random starting weights (seed ensemble), "
                "probabilities averaged",
                "Random search: the same settings, shared by all 5 MLPs",
                str(config.TUNE_TRIALS_ENSEMBLE),
            ],
            ["tuned_optuna", "single MLP with early stopping", "Optuna: the same settings", str(config.TUNE_TRIALS)],
            ["ensemble_optuna", "same as ensemble", "Optuna: the same settings", str(config.TUNE_TRIALS_ENSEMBLE)],
        ],
        columns=["Tier", "Model", "Tuning", "Settings tried"],
    ),
}

DESCRIPTIONS["m4"] = {
    "model": "Decision tree / random forest",
    "scaler": "No scaling (trees split one feature at a time)",
    "tiers": pd.DataFrame(
        [
            ["base", "single decision tree grown until every leaf is pure", "none (scikit-learn defaults)", "1"],
            [
                "tuned",
                "single pruned decision tree",
                "Random search: max depth 3 to 30, min leaf size 1 to 500, criterion (gini or entropy), "
                "pruning strength ccp_alpha 1e-7 to 0.01",
                str(config.TUNE_TRIALS),
            ],
            [
                "ensemble",
                "random forest: 200 trees, each on a bootstrap sample with a random share of features per split, "
                "probabilities averaged",
                "Random search: max depth (8, 12, 16, 24 or none), min leaf size 1 to 100, share of features "
                "per split 0.1 to 0.8",
                str(config.TUNE_TRIALS_ENSEMBLE),
            ],
            ["tuned_optuna", "single pruned decision tree", "Optuna: the same settings", str(config.TUNE_TRIALS)],
            ["ensemble_optuna", "same as ensemble", "Optuna: the same settings", str(config.TUNE_TRIALS_ENSEMBLE)],
        ],
        columns=["Tier", "Model", "Tuning", "Settings tried"],
    ),
}


def setting_ranges(values):
    """Readable groups for one hyperparameter's tried values: each value as is when there are few (layer sizes,
    criterion), else 5 ranges, log-spaced when the values span over 20x (C, gamma, alpha). Returns a function that
    labels one value, and the labels in order."""
    if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values) or values.nunique() <= 6:

        def missing(x):  # e.g. max_depth=None, stored as NaN
            return x is None or (isinstance(x, float) and np.isnan(x))

        def label(x):
            if missing(x):
                return "no limit"
            return (
                f"{x:g}" if isinstance(x, (int, float, np.number)) and not isinstance(x, (bool, np.bool_)) else str(x)
            )

        uniq = [x for x in dict.fromkeys(values.tolist()) if not missing(x)]
        try:
            uniq = sorted(uniq)
        except TypeError:  # mixed types: keep the order they were tried in
            pass
        order = [label(x) for x in uniq] + (["no limit"] if any(missing(x) for x in values.tolist()) else [])
        return label, list(dict.fromkeys(order))
    lo, hi = float(values.min()), float(values.max())
    edges = np.geomspace(lo, hi, 6) if lo > 0 and hi / lo > 20 else np.linspace(lo, hi, 6)
    num = lambda x: f"{x:.0f}" if abs(x) >= 10 else f"{x:.2g}"  # noqa: E731
    names = [f"{num(a)} to {num(b)}" for a, b in zip(edges[:-1], edges[1:])]
    return (lambda x: names[int(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, 4))]), names


def tuning_info(name):
    """Small summary of a saved model's search. The file's modification time is part of the cache key, so a
    replaced or retrained model is read again instead of showing the old model's search."""
    path = config.SAVED_DIR / f"{name}.joblib"
    return _tuning_info(str(path), path.stat().st_mtime_ns) if path.exists() else None


@st.cache_data(show_spinner="Reading the tuning results...", max_entries=20)
def _tuning_info(path, modified_time):
    """Loads the model once and keeps only what the page shows."""
    try:
        search = joblib.load(path).estimator_  # the fitted model inside the threshold wrapper
    except Exception:  # unreadable file: the page shows no tuning section, as for a missing model
        return None
    kind = type(search).__name__
    if kind not in SEARCHES:
        return {"method": "No tuning", "threshold": None}
    # Name the score when it is not PR-AUC (the SVM's own searches use accuracy)
    scoring = getattr(search, "scoring", "average_precision")
    method = SEARCHES[kind] if scoring == "average_precision" else f"{SEARCHES[kind]} (scored by {scoring})"
    if kind == "OptunaSearch":
        scores = search.trials_.score.to_numpy()
        table = search.trials_
    else:
        cv = pd.DataFrame(search.cv_results_)
        scores = cv.mean_test_score.to_numpy()
        table = pd.json_normalize(cv.params).assign(score=scores)
    table = table.rename(columns=lambda c: c.split("__")[-1])
    params = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    return {"method": method, "scores": scores, "table": table, "params": params, "best": search.best_score_}


@st.cache_data(show_spinner="Predicting the 30,000 test sessions (first time only)...", max_entries=20)
def _predict_scores(name):
    *_, X_test, y_test = load_data()
    model = load_model(name)  # shows an error and stops if the file cannot be read
    return y_test.to_numpy().astype(bool), model_scores(model, X_test), model.best_threshold_


def test_scores(name, up_to_date):
    """Test labels, the model's scores and the cut-off it picked on the validation set. From evaluate's saved file
    when it matches the current model (instant), otherwise by predicting the test set (slow for kNN)."""
    saved = saved_scores()
    if up_to_date and name in saved:
        return saved["y"], saved[name], float(saved[f"cut_{name}"])
    return _predict_scores(name)


st.title("Models", anchor=False)
st.caption("How each workstream's models are built and tuned, and how they score on the 30,000 held-out sessions.")

ws = st.segmented_control(
    "Workstream", list(FAMILIES), format_func=FAMILIES.get, default="m1", key="models_ws", required=True
)
results = load_results(ws)
desc = DESCRIPTIONS.get(ws)

if results.empty:
    st.warning(f"No results yet. Run `python -m src.train {ws}`.", icon=":material/warning:")
    st.stop()
# Bootstrap intervals and train scores from src/evaluate.py, kept only where its test cost matches the current
# results, so a model retrained after the last evaluate run never shows another model's numbers
ev = report("metrics")
extra = ["pr_auc_lo", "pr_auc_hi", "cost_lo", "cost_hi", "train_pr_auc", "overfit_gap"]
ev = ev.set_index("model") if ev is not None else pd.DataFrame(columns=["cost", *extra])
fresh = [n for n in results.index if n in ev.index and ev.loc[n, "cost"] == results.loc[n, "cost"]]
stale = [model_label(n) for n in results.index if n not in fresh]
shown = results.join(ev.loc[fresh, extra]).assign(name=[model_label(n) for n in results.index]).reset_index()

view = st.segmented_control(
    "View",
    ["Performance", "Tuning", "Explainability"],
    default="Performance",
    key="models_view",
    required=True,
    label_visibility="collapsed",
)

if view == "Performance":
    # ---------- metrics ----------
    with st.container(border=True):
        st.subheader("Performance metrics", anchor=False)
        if stale:
            st.caption(
                f"No up-to-date evaluation for {', '.join(stale)}: run `python -m src.evaluate` to add their 95% "
                "intervals, train scores and the error and importance sections."
            )

        # ---------- takeaway ----------
        own = results[~results.index.str.endswith("_optuna")]
        best, base_name = own.cost.idxmin(), f"{ws}_base"
        facts = [
            f"**Lowest test cost: {model_label(best)}**, cost {own.cost[best]:,.0f}, PR-AUC {own.pr_auc[best]:.4f}."
        ]
        if base_name in results.index and best != base_name:
            facts.append(
                f"That is {1 - own.cost[best] / results.cost[base_name]:.0%} below the untuned base "
                f"({results.cost[base_name]:,.0f})."
            )
        for t, label in TIERS.items():
            a, b = f"{ws}_{t}", f"{ws}_{t}_optuna"
            if a in results.index and b in results.index:
                facts.append(
                    f"{label}: Optuna's cost {results.cost[b]:,.0f} vs {results.cost[a]:,.0f} with the "
                    f"workstream's own search, in {results.fit_s[b] / results.fit_s[a]:.0%} of the fit time."
                )
        st.success("\n".join(f"- {f}" for f in facts), icon=":material/flag:")

        st.dataframe(
            shown[
                [
                    "name",
                    "pr_auc",
                    "auc",
                    "recall",
                    "precision",
                    "f1",
                    "acc",
                    "cost",
                    "threshold",
                    "train_pr_auc",
                    "overfit_gap",
                    "fit_s",
                ]
            ],
            hide_index=True,
            column_config={
                "name": "Model",
                "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                "auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
                "recall": st.column_config.NumberColumn("Recall", format="percent"),
                "precision": st.column_config.NumberColumn("Precision", format="percent"),
                "f1": st.column_config.NumberColumn("F1", format="%.4f"),
                "acc": st.column_config.NumberColumn("Accuracy", format="percent"),
                "cost": st.column_config.NumberColumn(
                    "Cost", format="%d", help=f"{config.C_FN} x FN + {config.C_FP} x FP"
                ),
                "threshold": st.column_config.NumberColumn("Cut-off", format="%.3f"),
                "train_pr_auc": st.column_config.NumberColumn(
                    "Train PR-AUC", format="%.4f", help="PR-AUC on 20,000 of the sessions the model was fit on"
                ),
                "overfit_gap": st.column_config.NumberColumn(
                    "Train - test gap", format="%.4f", help="Large gap = the model memorised its training sessions"
                ),
                "fit_s": st.column_config.NumberColumn("Fit time (s)", format="%.0f"),
            },
            alt=f"Test-set metrics of the {FAMILIES[ws]} models",
        )
        shown = shown.assign(tier=shown.name.str.split(" · ").str[1])
        left, right = st.columns(2)
        for col, metric, title, fmt in [
            (left, "pr_auc", "PR-AUC (higher is better)", ".4f"),
            (right, "cost", "Cost (lower is better)", ",.0f"),
        ]:
            order = "descending" if metric == "pr_auc" else "ascending"  # best model on top
            # Tier only ("ensemble optuna"): the family is in the page header, and full names get cut off
            y = alt.Y(
                "tier:N", title=None, sort=alt.EncodingSortField(metric, order=order), axis=alt.Axis(labelLimit=200)
            )
            bars = (
                alt.Chart(shown, title=title)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X(f"{metric}:Q", title=None, scale=alt.Scale(zero=metric == "cost")),
                    y=y,
                    tooltip=[
                        "name",
                        alt.Tooltip(f"{metric}:Q", format=fmt),
                        alt.Tooltip(f"{metric}_lo:Q", title="95% low", format=fmt),
                        alt.Tooltip(f"{metric}_hi:Q", title="95% high", format=fmt),
                    ],
                )
            )
            whiskers = alt.Chart(shown).mark_rule(color="black").encode(x=f"{metric}_lo:Q", x2=f"{metric}_hi:Q", y=y)
            col.altair_chart(bars + whiskers, alt=f"{title} of each {FAMILIES[ws]} model, with 95% bootstrap intervals")
        st.caption(
            "Black whiskers: 95% bootstrap intervals (1,000 resamples of the test sessions). Overlapping whiskers mean "
            "the difference between two models could be chance. Fit times come from separate runs, so they depend on "
            "what else the computer was doing."
        )

        # Precision-recall curves, from the test scores src/evaluate.py saved (only models it scored as they are now)
        saved = saved_scores()
        pr_models = [n for n in fresh if n in saved]
        if not pr_models:
            st.caption("Run `python -m src.evaluate` to add the precision-recall curves.")
        else:
            lines = []
            for n in pr_models:
                precision, recall, _ = precision_recall_curve(saved["y"], saved[n])
                keep = np.unique(np.linspace(0, len(recall) - 1, 300).astype(int))  # 300 points draw the same line
                lines.append(
                    pd.DataFrame({"Model": model_label(n), "Recall": recall[keep], "Precision": precision[keep]})
                )
            chosen = shown[shown.model.isin(pr_models)].rename(
                columns={"name": "Model", "recall": "Recall", "precision": "Precision"}
            )
            color = alt.Color("Model:N", title=None)
            st.altair_chart(
                alt.Chart(pd.concat(lines), title="Precision-recall curves on the test set")
                .mark_line()
                .encode(
                    x=alt.X("Recall:Q", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("Precision:Q", scale=alt.Scale(domain=[0, 1])),
                    color=color,
                )
                + alt.Chart(chosen)
                .mark_point(size=90, filled=True)
                .encode(
                    x="Recall:Q",
                    y="Precision:Q",
                    color=color,
                    tooltip=[
                        "Model",
                        alt.Tooltip("threshold:Q", title="Cut-off", format=".3f"),
                        alt.Tooltip("Recall:Q", format=".1%"),
                        alt.Tooltip("Precision:Q", format=".1%"),
                    ],
                ),
                alt=f"Precision-recall curves of the {FAMILIES[ws]} models, with each model's chosen cut-off marked",
            )
            st.caption(
                "A curve further to the top right is better at every cut-off. Dots mark where each model actually "
                "operates, at the cut-off chosen for the lowest cost: high recall, because missed buyers cost the most."
            )

    # ---------- cut-off and confusion matrix ----------
    with st.container(border=True):
        st.subheader("Threshold analysis and confusion matrix", anchor=False)
        available = [n for n in results.index if (config.SAVED_DIR / f"{n}.joblib").exists()]
        if not available:
            st.info("No saved models found in models/saved. Train them first.", icon=":material/info:")
        else:
            pick = st.segmented_control(
                "Model", available, format_func=model_label, default=available[0], key=f"cm_{ws}", required=True
            )
            y, s, cut = test_scores(pick, pick in fresh)

            # Cost at 200 cut-offs spread over the score range (quantiles, so kNN's few distinct scores are covered)
            cuts = np.unique(np.append(np.quantile(s, np.linspace(0, 1, 201)), cut))
            cuts = cuts[
                (cuts > s.min()) | (cuts == cut)
            ]  # the lowest score means "offer to everyone": its huge cost squashes the chart
            missed = np.array([(y & (s < c)).sum() for c in cuts]) * config.C_FN
            wasted = np.array([(~y & (s >= c)).sum() for c in cuts]) * config.C_FP
            best = cuts[np.argmin(missed + wasted)]
            curve = pd.DataFrame(
                {
                    "Cut-off": cuts,
                    "Total cost": missed + wasted,
                    f"{config.C_FN} x missed buyers": missed,
                    f"{config.C_FP} x wasted offers": wasted,
                }
            ).melt("Cut-off", var_name="Part", value_name="Cost")
            marks = pd.DataFrame(
                {
                    "Cut-off": [cut, best],
                    "Label": ["Used (chosen on validation)", "Best on test"],
                }
            )
            # SVM scores are distances with no fixed range (here -14 to 40): zoom on the valley, where the total
            # cost is within twice its lowest, so the trade-off around the cut-off is readable
            scale, y_scale = alt.Scale(), alt.Scale()
            if s.min() < 0 or s.max() > 1:
                valley = cuts[missed + wasted <= 2 * (missed + wasted).min()]
                lo, hi = min(valley.min(), cut, best), max(valley.max(), cut, best)
                scale = alt.Scale(domain=[lo, hi], nice=False)
                y_scale = alt.Scale(domain=[0, (missed + wasted)[(cuts >= lo) & (cuts <= hi)].max()])
            st.altair_chart(
                alt.Chart(curve, title="Cost at every cut-off")
                .mark_line(
                    interpolate="step-before", strokeWidth=2.5, clip=True
                )  # between two scores, predictions match the next
                .encode(
                    x=alt.X("Cut-off:Q", scale=scale),
                    y=alt.Y("Cost:Q", scale=y_scale),
                    color=alt.Color("Part:N", title=None),
                    tooltip=[alt.Tooltip("Cut-off:Q", format=".3f"), "Part", alt.Tooltip("Cost:Q", format=",")],
                )
                + alt.Chart(marks).mark_rule(strokeDash=[4, 4], strokeWidth=1.5).encode(x="Cut-off:Q")
                # Wide invisible copy of each line, so its tooltip is easy to hover
                + alt.Chart(marks)
                .mark_rule(strokeWidth=12, opacity=0)
                .encode(x="Cut-off:Q", tooltip=["Label", alt.Tooltip("Cut-off:Q", format=".3f")]),
                alt=f"Test cost of {model_label(pick)} at every cut-off, split into missed buyers and wasted offers",
            )
            total = dict(zip(cuts, missed + wasted))
            with st.container(horizontal=True):
                st.metric("Cut-off chosen on validation", f"{cut:.3f}", border=True)
                st.metric("Test cost at that cut-off", f"{total[cut]:,}", border=True)
                st.metric("Best cut-off on test", f"{best:.3f}", border=True)
                st.metric(
                    "Test cost at best cut-off",
                    f"{total[best]:,}",
                    f"{total[best] - total[cut]:+,}" if total[best] != total[cut] else None,
                    delta_color="inverse",
                    border=True,
                )
            n_scores = len(np.unique(s))
            steps = (
                f" This model gives only {n_scores} different scores (e.g. k neighbours vote in steps of 1/k), "
                "so the cost jumps between them instead of changing smoothly."
                if n_scores <= 20
                else ""
            )
            st.caption(
                "Lowering the cut-off sends more offers: fewer missed buyers but more wasted offers. The cut-off is "
                "picked on the validation set, so a small gap to the test-set best means the choice carries over to "
                "new sessions." + steps
            )

            pred = s >= cut  # same rule the threshold wrapper uses in predict()
            cm = np.array([[(~y & ~pred).sum(), (~y & pred).sum()], [(y & ~pred).sum(), (y & pred).sum()]])
            cells = pd.DataFrame(
                [
                    {"Actual": a, "Predicted": p, "Sessions": int(cm[i, j]), "Share": cm[i, j] / cm.sum()}
                    for i, a in enumerate(["Did not buy", "Bought"])
                    for j, p in enumerate(["No offer", "Offer"])
                ]
            )
            base = alt.Chart(cells).encode(
                x=alt.X(
                    "Predicted:N",
                    title="Model's decision",
                    sort=["No offer", "Offer"],
                    axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=13),
                ),
                y=alt.Y("Actual:N", title="Actually", sort=["Did not buy", "Bought"], axis=alt.Axis(labelFontSize=13)),
            )
            st.altair_chart(
                (
                    base.mark_rect().encode(color=alt.Color("Sessions:Q", legend=None, scale=alt.Scale(scheme="blues")))
                    + base.mark_text(fontSize=16, fontWeight="bold").encode(
                        text=alt.Text("Sessions:Q", format=","),
                        # white on the dark (large) cells, black on the light ones
                        color=alt.condition(alt.datum.Share > 0.3, alt.value("white"), alt.value("black")),
                    )
                ).properties(height=220),
                alt=f"Confusion matrix of {model_label(pick)} on the test set",
            )
            tn, fp, fn, tp = cm.ravel()
            with st.container(horizontal=True):
                st.metric("Buyers caught (TP)", f"{tp:,}", border=True)
                st.metric("Missed buyers (FN)", f"{fn:,}", border=True)
                st.metric("Wasted offers (FP)", f"{fp:,}", border=True)
                st.metric("Correctly skipped (TN)", f"{tn:,}", border=True)

if view == "Tuning":
    # ---------- how it trains ----------
    with st.container(border=True):
        st.subheader("Training pipeline", anchor=False)
        if desc is None:
            st.info(f"The training description for {FAMILIES[ws]} is coming next.", icon=":material/construction:")
        else:
            default_cutoff = (
                f"Pick the cut-off that minimises<br/>{config.C_FN} x missed buyers + {config.C_FP} x wasted offers"
            )
            st.mermaid_chart(
                f"""flowchart LR
        A[200k sessions] --> B[Split 70 / 15 / 15]
        B --> C[Fill gaps: median / most frequent]
        C --> D["{desc["scaler"]} + one-hot encoding"]
        D --> E["{desc["model"]}"]
        E --> F["{desc.get("cutoff", default_cutoff)}"]
        F --> G[Score on the test set]""",
                alt=f"Training pipeline of the {desc['model']} models",
            )
            st.caption(
                desc.get(
                    "caption",
                    f"Every search scores settings by PR-AUC with 3-fold cross-validation on the same "
                    f"{config.TUNE_ROWS:,}-session sample, then refits the best settings on all training sessions.",
                )
            )
            st.dataframe(desc["tiers"], hide_index=True, alt=f"{desc['model']} tiers and how each is tuned")

    # ---------- tuning uplift ----------
    steps = [t for t in ("base", "tuned", "ensemble") if f"{ws}_{t}" in results.index]
    if "base" in steps and len(steps) > 1:
        with st.container(border=True):
            st.subheader("Tuning improvement", anchor=False)
            st.caption("Test-set score of each tier. The change is measured against the untuned base model.")
            base = results.loc[f"{ws}_base"]
            for metric, label, fmt, delta_fmt, color in [
                ("pr_auc", "PR-AUC", "{:.4f}", "{:+.4f}", "normal"),
                ("cost", "Cost", "{:,.0f}", "{:+,.0f}", "inverse"),  # lower cost is better
            ]:
                with st.container(horizontal=True):
                    for t in steps:
                        v = results.loc[f"{ws}_{t}", metric]
                        st.metric(
                            f"{label} · {t}",
                            fmt.format(v),
                            None if t == "base" else delta_fmt.format(v - base[metric]),
                            delta_color=color,
                            border=True,
                        )

    # ---------- tuning ----------
    infos = {n: tuning_info(n) for n in results.index}
    # tuned next to tuned_optuna, ensemble next to ensemble_optuna, so each search method faces Optuna on the same model
    searched = dict(
        sorted(((n, i) for n, i in infos.items() if i and "scores" in i), key=lambda kv: kv[0].split("_")[1] != "tuned")
    )
    tier_of = lambda n: TIERS.get(n.split("_")[1], n)  # noqa: E731
    with st.container(border=True):
        st.subheader("Hyperparameter tuning", anchor=False)
        if not searched:
            st.info("No saved tuned models found in models/saved. Train them first.", icon=":material/info:")
        else:
            st.caption(
                "Each pair tunes the same model on the same sample and folds with a similar budget, so the main "
                "difference is how the next setting to try is chosen. CV score is PR-AUC unless the method names "
                "another score."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Tier": tier_of(n),
                            "Method": i["method"],
                            "Settings tried": len(i["scores"]),
                            "Best CV score": i["best"],
                            "Found at try": int(np.argmax(i["scores"])) + 1,
                            "Test PR-AUC": results.loc[n, "pr_auc"],
                            "Test cost": results.loc[n, "cost"],
                            "Fit time (s)": results.loc[n, "fit_s"],
                            "Best settings": ", ".join(
                                f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}"
                                for k, v in i["params"].items()
                            ),
                        }
                        for n, i in searched.items()
                    ]
                ),
                hide_index=True,
                column_config={
                    "Best CV score": st.column_config.NumberColumn(format="%.4f"),
                    "Test PR-AUC": st.column_config.NumberColumn(format="%.4f"),
                    "Test cost": st.column_config.NumberColumn(format="%d"),
                    "Fit time (s)": st.column_config.NumberColumn(format="%.0f"),
                },
                alt="Search method, budget, best settings and test scores of each tuned model",
            )
            curves = pd.concat(
                pd.DataFrame(
                    {
                        "Tier": tier_of(n),
                        "Method": i["method"],
                        "Try": np.arange(1, len(i["scores"]) + 1),
                        "Best so far": np.maximum.accumulate(i["scores"]),
                    }
                )
                for n, i in searched.items()
            )
            st.altair_chart(
                alt.Chart(curves, title="Best CV score found so far, by try")
                .mark_line(interpolate="step-after", point=True)  # best-so-far only changes at a try
                .encode(
                    x=alt.X("Try:Q"),
                    y=alt.Y("Best so far:Q", title="CV score", scale=alt.Scale(zero=False)),
                    color=alt.Color("Method:N", title=None),
                    column=alt.Column("Tier:N", title=None, sort=list(TIERS.values())),
                    tooltip=["Tier", "Method", "Try", alt.Tooltip("Best so far:Q", format=".4f")],
                )
                .resolve_scale(y="independent"),
                alt="Best cross-validated score found after each try, search methods compared per tier",
            )
            tuned = searched.get(f"{ws}_tuned")
            if ws == "m1" and tuned:
                # One line per weighting, sorted by k, so the rise-peak-fall shape is visible; star = chosen setting
                tried = tuned["table"].sort_values("n_neighbors")
                chosen = pd.DataFrame([{**tuned["params"], "score": tuned["best"]}])
                chosen["label"] = f"chosen: k = {chosen.n_neighbors[0]}, {chosen.weights[0]}"
                x = alt.X("n_neighbors:Q", title="k (neighbours)", scale=alt.Scale(type="log"))
                y = alt.Y("score:Q", title="CV PR-AUC", scale=alt.Scale(zero=False))
                st.altair_chart(
                    alt.layer(
                        alt.Chart(tried)
                        .mark_line(point=True)
                        .encode(
                            x=x,
                            y=y,
                            color=alt.Color("weights:N", title="Weights"),
                            tooltip=["n_neighbors", "weights", alt.Tooltip("score:Q", format=".4f")],
                        ),
                        alt.Chart(chosen)
                        .mark_point(shape="diamond", size=250, filled=True, color="black")
                        .encode(x=x, y=y),
                        alt.Chart(chosen)
                        .mark_text(align="left", dx=12, dy=12, fontWeight="bold")
                        .encode(x=x, y=y, text="label:N"),
                        title=f"{tuned['method']}: CV PR-AUC by k",
                    ),
                    alt="Cross-validated PR-AUC against k for each weighting, with the chosen setting marked",
                )
                st.caption(
                    "Too small a k copies noise, too large a k blurs buyers and non-buyers together: the score "
                    "rises, peaks and falls. The diamond marks the setting the tuned model uses."
                )

            # Ensemble: trials grouped into ranges, best score per range, so each setting shows one clear trend
            ens = [
                searched[n]["table"]
                for n in (f"{ws}_ensemble", f"{ws}_ensemble_optuna")
                if n in searched and {"max_features", "n_neighbors"} <= set(searched[n]["table"])
            ]
            own = searched.get(f"{ws}_ensemble", {}).get("params", {})
            if ens:
                trials = pd.concat(ens)
                st.markdown("**Ensemble: best CV PR-AUC in each range of settings**")
                ranges = {
                    "max_features": ("Share of features each kNN sees", [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "%"),
                    "n_neighbors": ("k (neighbours)", [0, 5, 10, 20, 50, 100, 200, 400], ""),
                }
                for col, (field, (title, edges, unit)) in zip(st.columns(2), ranges.items()):
                    pct = unit == "%"
                    names = [
                        (f"{lo:.0%}-{hi:.0%}" if lo else f"<{hi:.0%}") if pct else f"{lo + 1}-{hi}"
                        for lo, hi in zip(edges[:-1], edges[1:])
                    ]
                    bins = pd.cut(trials[field], edges, labels=names)
                    best = trials.groupby(bins, observed=True).score.max().reset_index(name="score")
                    best["Range"] = best[field].astype(str)
                    pick = pd.cut(pd.Series([own.get(field, np.nan)]), edges, labels=names).astype(str)[0]
                    best["Chosen"] = np.where(best.Range == pick, "Chosen setting", "Other ranges")
                    x = alt.X("Range:N", title=title, sort=names, axis=alt.Axis(labelAngle=0))
                    y = alt.Y("score:Q", title="Best CV PR-AUC", scale=alt.Scale(zero=False))
                    col.altair_chart(
                        alt.Chart(best).mark_line(color="#999999").encode(x=x, y=y)
                        + alt.Chart(best)
                        .mark_point(filled=True, size=120, opacity=1)
                        .encode(
                            x=x,
                            y=y,
                            color=alt.Color(
                                "Chosen:N",
                                title=None,
                                scale=alt.Scale(
                                    domain=["Chosen setting", "Other ranges"], range=["#E69F00", "#0072B2"]
                                ),
                                legend=alt.Legend(orient="bottom"),
                            ),
                            tooltip=["Range", alt.Tooltip("score:Q", title="Best CV PR-AUC", format=".4f")],
                        ),
                        alt=f"Best cross-validated PR-AUC in each range of {title.lower()}, chosen range highlighted",
                    )
                st.caption(
                    "Every setting tried by random search and Optuna, grouped into ranges; each dot is the best score "
                    "in its range. The peak shows which share of features and which k suit the ensemble; orange "
                    "marks the range the final ensemble uses."
                )

            # SVM, MLP and trees: the best CV score in each range of every setting tried, so the chosen setting can be
            # seen sitting at the peak (kNN has its own charts above)
            for tier, tier_label in (("tuned", "Single model"), ("ensemble", "Ensemble")):
                if ws == "m1":
                    break
                names = [n for n in (f"{ws}_{tier}", f"{ws}_{tier}_optuna") if n in searched]
                same = [n for n in names if "scored by" not in searched[n]["method"]]  # one score scale: PR-AUC
                if not same:
                    continue
                trials = pd.concat(searched[n]["table"].assign(Method=searched[n]["method"]) for n in same)
                settings = [c for c in trials if c not in ("score", "Method") and trials[c].astype(str).nunique() > 1]
                chosen = searched[same[0]]  # the tier's own model when it is scored by PR-AUC, else Optuna's
                st.markdown(f"**{tier_label}: best CV PR-AUC in each range of each setting**")
                cols = st.columns(3)
                for i, field in enumerate(settings):
                    label, order = setting_ranges(trials[field])
                    best = (
                        trials.assign(Range=trials[field].map(label))
                        .groupby(["Range", "Method"])
                        .score.max()
                        .reset_index()
                    )
                    pick = label(chosen["params"].get(field))
                    star = best[(best.Range == pick) & (best.Method == chosen["method"])]
                    x = alt.X("Range:N", title=field, sort=order, axis=alt.Axis(labelAngle=-30, labelLimit=120))
                    y = alt.Y("score:Q", title="Best CV PR-AUC", scale=alt.Scale(zero=False))
                    cols[i % 3].altair_chart(
                        alt.Chart(best)
                        .mark_line(point=True)
                        .encode(
                            x=x,
                            y=y,
                            color=alt.Color("Method:N", title=None, legend=alt.Legend(orient="bottom")),
                            tooltip=["Method", "Range", alt.Tooltip("score:Q", title="Best CV PR-AUC", format=".4f")],
                        )
                        + alt.Chart(star)
                        .mark_point(shape="diamond", size=220, filled=True, color="black")
                        .encode(x=x, y=y),
                        alt=f"{tier_label}: best cross-validated PR-AUC in each range of {field}",
                    )
                note = (
                    " The SVM's own search is left out: it scored settings by accuracy, a different scale."
                    if len(same) < len(names)
                    else ""
                )
                st.caption(
                    "Every setting tried, grouped into ranges; each point is the best score in its range. Where the "
                    "line peaks is the range that suits the model; the diamond marks the setting "
                    f"{model_label(same[0])} uses.{note}"
                )

if view == "Explainability":
    final = f"{ws}_ensemble"
    sub, prof, imp = report("subgroups"), report("error_profiles"), report("importance")
    shap_values = report("shap")

    # ---------- feature importance ----------
    with st.container(border=True):
        st.subheader(f"Feature importance ({model_label(final)})", anchor=False)
        if final not in fresh or imp is None:
            st.info("Run `python -m src.evaluate` to compute feature importance.", icon=":material/info:")
        else:
            top = (
                imp[imp.model == final]
                .nlargest(10, "importance")
                .assign(lo=lambda d: d.importance - d["std"], hi=lambda d: d.importance + d["std"])
            )
            y = alt.Y("feature:N", title=None, sort="-x")
            st.altair_chart(
                alt.Chart(top)
                .mark_bar(cornerRadiusEnd=4)
                .encode(
                    x=alt.X("importance:Q", title="Drop in test PR-AUC when the feature is shuffled"),
                    y=y,
                    tooltip=["feature", alt.Tooltip("importance:Q", format=".4f"), alt.Tooltip("std:Q", format=".4f")],
                )
                + alt.Chart(top).mark_rule(color="black").encode(x="lo:Q", x2="hi:Q", y=y),
                alt=f"Top 10 features of {model_label(final)} by permutation importance",
            )
            st.caption("Permutation importance on 5,000 test sessions, 3 repeats; whiskers are ± 1 standard deviation.")

    # ---------- SHAP (MLP and trees only: SHAP takes about 70 s per session for the kNN and SVM ensembles) ----------
    if final in SHAP_MODELS:
        with st.container(border=True):
            st.subheader(f"SHAP analysis ({model_label(final)})", anchor=False)
            if final not in fresh or shap_values is None or not (shap_values.model == final).any():
                st.info("Run `python -m src.evaluate` to compute SHAP values.", icon=":material/info:")
            else:
                # SHAP values are in probability; shown in percentage points
                # Text features have no value rank; -1 instead of empty, since Vega-Lite drops dots with no colour value
                d = shap_values[shap_values.model == final].assign(
                    pts=lambda d: d.shap * 100, level=lambda d: d.level.fillna(-1)
                )
                order = d.assign(size=d.pts.abs()).groupby("feature")["size"].mean().nlargest(12)
                d = d[d.feature.isin(order.index)]
                y = alt.Y("feature:N", title=None, sort=list(order.index))
                left, right = st.columns([2, 3])
                left.altair_chart(
                    alt.Chart(order.rename("size").reset_index(), title="Average impact")
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("size:Q", title="Mean |SHAP| (% points)"),
                        y=y,
                        tooltip=["feature", alt.Tooltip("size:Q", title="Mean |SHAP|", format=".2f")],
                    ),
                    alt=f"Features ranked by their average SHAP impact on {model_label(final)}",
                )
                right.altair_chart(
                    alt.Chart(d, title="Each dot is one session")
                    .transform_calculate(jitter="sqrt(-2 * log(random())) * cos(2 * PI * random())")
                    .mark_circle(size=16, opacity=0.6)
                    .encode(
                        x=alt.X("pts:Q", title="Effect on chance of buying (% points)"),
                        y=y,
                        yOffset=alt.YOffset("jitter:Q", scale=alt.Scale(domain=[-4, 4])),
                        color=alt.condition(
                            "datum.level >= 0",
                            alt.Color(
                                "level:Q",
                                title="Feature value",
                                scale=alt.Scale(scheme="redblue", reverse=True, domain=[0, 1]),
                                legend=alt.Legend(format=".0%", title="Value rank"),
                            ),
                            alt.value("#999999"),
                        ),
                        tooltip=["feature", "value", alt.Tooltip("pts:Q", title="Effect (% points)", format="+.2f")],
                    ),
                    alt=f"SHAP values of {model_label(final)}: direction and size of each feature's effect per session",
                )
                st.caption(
                    "SHAP splits each prediction into one share per feature; the shares add up to the session's chance "
                    "of buying minus the average. Right: red dots are sessions with a high value of that feature, blue "
                    "low, grey for text features (month, visitor type). Dots to the right raise the chance of buying. "
                    "300 test sessions, permutation method with 100 background sessions."
                )

    # ---------- where it goes wrong ----------
    with st.container(border=True):
        st.subheader(f"Error analysis ({model_label(final)})", anchor=False)
        if final not in fresh or sub is None or prof is None:
            st.info(
                "Run `python -m src.evaluate` to analyse the errors of the current ensemble.", icon=":material/info:"
            )
        else:
            months = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]  # calendar order
            rates = (
                sub[sub.model == final]
                .rename(columns={"missed_buyer_rate": "Buyers missed", "wasted_offer_rate": "Non-buyers sent an offer"})
                .melt(["segment", "group", "sessions"], ["Buyers missed", "Non-buyers sent an offer"], "Error", "Rate")
            )
            st.markdown("**Error rates by session group**")
            # One chart per grouping, all on the same 0-to-max scale so bar heights compare across charts
            y = alt.Y("Rate:Q", title=None, axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, rates.Rate.max()]))
            color = alt.Color("Error:N", title=None, legend=alt.Legend(orient="bottom"))
            cols = st.columns(3)
            for slot, segment in zip([*cols, st.container()], ["Page value", "Visitor type", "Weekend", "Month"]):
                part = rates[rates.segment == segment]
                order = [m for m in months if m in set(part.group)] if segment == "Month" else list(part.group.unique())
                slot.altair_chart(
                    alt.Chart(part, title=segment)
                    .mark_bar(cornerRadiusEnd=4)
                    .encode(
                        x=alt.X("group:N", title=None, sort=order, axis=alt.Axis(labelAngle=0)),
                        xOffset="Error:N",
                        y=y,
                        color=color,
                        tooltip=["group", "sessions", "Error", alt.Tooltip("Rate:Q", format=".1%")],
                    ),
                    alt=f"Share of buyers missed and of non-buyers sent an offer by {model_label(final)}, by {segment}",
                )
            st.caption(
                "A group with a much higher missed-buyer rate than the rest is where the model is least reliable."
            )
            st.dataframe(
                prof[prof.model == final].drop(columns="model"),
                hide_index=True,
                column_config={
                    "outcome": "Outcome",
                    "sessions": st.column_config.NumberColumn("Sessions", format="%d"),
                },
                alt=f"Median session features for each prediction outcome of {model_label(final)}",
            )
            st.caption("Median of each feature per outcome: what missed buyers and wasted offers look like.")
