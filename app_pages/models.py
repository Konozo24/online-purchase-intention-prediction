"""Page 3: how each workstream's models are built and tuned, and how they score on the test set."""

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix

from app_pages.common import FAMILIES, load_data, load_results, model_label
from models import m1_knn, m2_svm
from src import config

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
                    f"Grid search: k in {m1_knn.K_VALUES}, weights in {m1_knn.WEIGHTS}",
                    str(len(m1_knn.K_VALUES) * len(m1_knn.WEIGHTS)),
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
    "model": "Support Vector Machine (SVM)",
    "scaler": "StandardScaler",

    "tiers": pd.DataFrame(
        [
            [
                "base",
                "Single RBF SVM",
                "No tuning (scikit-learn defaults)",
                "1"
            ],
            [
                "tuned",
                "Single RBF SVM",
                "RandomizedSearchCV: C, gamma, shrinking",
                str(config.TUNE_TRIALS)
            ],
            [
                "ensemble",
                "Bagging of calibrated RBF SVMs",
                "RandomizedSearchCV: C, gamma, "
                "n_estimators, max_samples, bootstrap",
                str(config.TUNE_TRIALS_ENSEMBLE)
            ],
            [
                "tuned_optuna",
                "Optuna-tuned SVM",
                "Optuna hyperparameter optimization",
                str(config.TUNE_TRIALS)
            ],
            [
                "ensemble_optuna",
                "Optuna-tuned SVM ensemble",
                "Optuna ensemble optimization",
                str(config.TUNE_TRIALS_ENSEMBLE)
            ]
        ],
        columns=[
            "Tier",
            "Model",
            "Tuning",
            "Settings tried"
        ]
    )
}


@st.cache_data(show_spinner="Reading the tuning results...", max_entries=20)
def tuning_info(name):
    """Small summary of a saved model's search (loads the model once, keeps only what the page shows)."""
    path = config.SAVED_DIR / f"{name}.joblib"
    if not path.exists():
        return None
    search = joblib.load(path).estimator_  # the fitted model inside the threshold wrapper
    kind = type(search).__name__
    if kind not in SEARCHES:
        return {"method": "No tuning", "threshold": None}
    if kind == "OptunaSearch":
        scores = search.trials_.score.to_numpy()
        table = search.trials_
    else:
        cv = pd.DataFrame(search.cv_results_)
        scores = cv.mean_test_score.to_numpy()
        table = pd.json_normalize(cv.params).assign(score=scores)
    table = table.rename(columns=lambda c: c.split("__")[-1])
    params = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    return {"method": SEARCHES[kind], "scores": scores, "table": table, "params": params, "best": search.best_score_}


@st.cache_data(show_spinner="Predicting the 30,000 test sessions (first time only)...", max_entries=20)
def test_confusion(name):
    *_, X_test, y_test = load_data()
    model = joblib.load(config.SAVED_DIR / f"{name}.joblib")
    return confusion_matrix(y_test, model.predict(X_test), labels=[0, 1])


st.title("Models", anchor=False)
st.caption("How each workstream's models are built and tuned, and how they score on the 30,000 held-out sessions.")

ws = st.segmented_control(
    "Workstream", list(FAMILIES), format_func=FAMILIES.get, default="m1", key="models_ws", required=True
)
results = load_results(ws)
desc = DESCRIPTIONS.get(ws)

# ---------- how it trains ----------
with st.container(border=True):
    st.subheader("How it is trained", anchor=False)
    if desc is None:
        st.info(f"The training description for {FAMILIES[ws]} is coming next.", icon=":material/construction:")
    else:
        st.mermaid_chart(
            f"""flowchart LR
    A[200k sessions] --> B[Split 70 / 15 / 15]
    B --> C[Fill gaps: median / most frequent]
    C --> D[{desc["scaler"]} + one-hot encoding]
    D --> E["{desc["model"]}"]
    E --> F[Pick the cut-off that minimises\\n{config.C_FN} x missed buyers + {config.C_FP} x wasted offers]
    F --> G[Score on the test set]""",
            alt=f"Training pipeline of the {desc['model']} models",
        )
        st.caption(
            f"Every search scores settings by PR-AUC with 3-fold cross-validation on the same "
            f"{config.TUNE_ROWS:,}-session sample, then refits the best settings on all training sessions."
        )
        st.dataframe(desc["tiers"], hide_index=True, alt=f"{desc['model']} tiers and how each is tuned")

# ---------- metrics ----------
with st.container(border=True):
    st.subheader("Test-set results", anchor=False)
    if results.empty:
        st.warning(f"No results yet. Run `python -m src.train {ws}`.", icon=":material/warning:")
        st.stop()
    shown = results.assign(name=[model_label(n) for n in results.index]).reset_index()
    st.dataframe(
        shown[["name", "pr_auc", "auc", "recall", "precision", "f1", "acc", "cost", "threshold", "fit_s"]],
        hide_index=True,
        column_config={
            "name": "Model",
            "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
            "auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
            "recall": st.column_config.NumberColumn("Recall", format="percent"),
            "precision": st.column_config.NumberColumn("Precision", format="percent"),
            "f1": st.column_config.NumberColumn("F1", format="%.4f"),
            "acc": st.column_config.NumberColumn("Accuracy", format="percent"),
            "cost": st.column_config.NumberColumn("Cost", format="%d", help=f"{config.C_FN} x FN + {config.C_FP} x FP"),
            "threshold": st.column_config.NumberColumn("Cut-off", format="%.3f"),
            "fit_s": st.column_config.NumberColumn("Fit time (s)", format="%.0f"),
        },
        alt=f"Test-set metrics of the {FAMILIES[ws]} models",
    )
    left, right = st.columns(2)
    for col, metric, title, fmt in [
        (left, "pr_auc", "PR-AUC (higher is better)", ".4f"),
        (right, "cost", "Cost (lower is better)", ",.0f"),
    ]:
        col.altair_chart(
            alt.Chart(shown, title=title)
            .mark_bar()
            .encode(
                x=alt.X(f"{metric}:Q", title=None, scale=alt.Scale(zero=metric == "cost")),
                y=alt.Y("name:N", title=None, sort="-x" if metric == "pr_auc" else "x"),
                tooltip=["name", alt.Tooltip(f"{metric}:Q", format=fmt)],
            ),
            alt=f"{title} of each {FAMILIES[ws]} model",
        )
    st.caption("Fit times come from separate runs, so they depend on what else the computer was doing.")

# ---------- tuning ----------
infos = {n: tuning_info(n) for n in results.index}
searched = {n: i for n, i in infos.items() if i and "scores" in i}
with st.container(border=True):
    st.subheader("Tuning", anchor=False)
    if not searched:
        st.info("No saved tuned models found in models/saved. Train them first.", icon=":material/info:")
    else:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": model_label(n),
                        "Method": i["method"],
                        "Settings tried": len(i["scores"]),
                        "Best CV PR-AUC": i["best"],
                        "Found at try": int(np.argmax(i["scores"])) + 1,
                        "Best settings": ", ".join(
                            f"{k} = {v:.3g}" if isinstance(v, float) else f"{k} = {v}" for k, v in i["params"].items()
                        ),
                    }
                    for n, i in searched.items()
                ]
            ),
            hide_index=True,
            column_config={"Best CV PR-AUC": st.column_config.NumberColumn(format="%.4f")},
            alt="Search method, budget and best settings of each tuned model",
        )
        curves = pd.concat(
            pd.DataFrame(
                {
                    "Model": model_label(n),
                    "Try": np.arange(1, len(i["scores"]) + 1),
                    "Best so far": np.maximum.accumulate(i["scores"]),
                }
            )
            for n, i in searched.items()
        )
        st.altair_chart(
            alt.Chart(curves, title="Best CV PR-AUC found so far, by try")
            .mark_line(point=True)
            .encode(
                x=alt.X("Try:Q"),
                y=alt.Y("Best so far:Q", title="CV PR-AUC", scale=alt.Scale(zero=False)),
                color=alt.Color("Model:N", title=None),
                tooltip=["Model", "Try", alt.Tooltip("Best so far:Q", format=".4f")],
            ),
            alt="Best cross-validated PR-AUC found after each try, per tuned model",
        )
        st.caption("Grid search tries settings in a fixed order, so its curve depends on that order.")

        grid = searched.get(f"{ws}_tuned")
        if ws == "m1" and grid and grid["method"] == "Grid search":
            st.altair_chart(
                alt.Chart(grid["table"], title="Grid search: CV PR-AUC for every k and weighting")
                .mark_line(point=True)
                .encode(
                    x=alt.X("n_neighbors:Q", title="k (neighbours)", scale=alt.Scale(type="log")),
                    y=alt.Y("score:Q", title="CV PR-AUC", scale=alt.Scale(zero=False)),
                    color=alt.Color("weights:N", title="Weights"),
                    tooltip=["n_neighbors", "weights", alt.Tooltip("score:Q", format=".4f")],
                ),
                alt="Cross-validated PR-AUC of every k and weighting in the kNN grid",
            )

# ---------- confusion matrix ----------
with st.container(border=True):
    st.subheader("Confusion matrix on the test set", anchor=False)
    available = [n for n in results.index if (config.SAVED_DIR / f"{n}.joblib").exists()]
    if not available:
        st.info("No saved models found in models/saved. Train them first.", icon=":material/info:")
    else:
        pick = st.segmented_control(
            "Model", available, format_func=model_label, default=available[0], key=f"cm_{ws}", required=True
        )
        cm = test_confusion(pick)
        cells = pd.DataFrame(
            [
                {"Actual": a, "Predicted": p, "Sessions": int(cm[i, j]), "Share": cm[i, j] / cm.sum()}
                for i, a in enumerate(["Did not buy", "Bought"])
                for j, p in enumerate(["No offer", "Offer"])
            ]
        )
        base = alt.Chart(cells).encode(
            x=alt.X("Predicted:N", sort=["No offer", "Offer"]), y=alt.Y("Actual:N", sort=["Did not buy", "Bought"])
        )
        st.altair_chart(
            (
                base.mark_rect().encode(color=alt.Color("Sessions:Q", legend=None))
                + base.mark_text(fontSize=16).encode(text=alt.Text("Sessions:Q", format=","))
            ).properties(height=260),
            alt=f"Confusion matrix of {model_label(pick)} on the test set",
        )
        tn, fp, fn, tp = cm.ravel()
        with st.container(horizontal=True):
            st.metric("Buyers caught (TP)", f"{tp:,}", border=True)
            st.metric("Missed buyers (FN)", f"{fn:,}", border=True)
            st.metric("Wasted offers (FP)", f"{fp:,}", border=True)
            st.metric("Correctly skipped (TN)", f"{tn:,}", border=True)
