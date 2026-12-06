"""Page 4: the four model families side by side on the test set, to shortlist the model the project recommends."""

import hashlib

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve

from app_pages.common import FAMILIES, load_results, model_label, report, saved_scores
from src import config

st.title("Compare families", anchor=False)
st.caption("Each family's best model (its lowest-cost tier), scored on the same 30,000 held-out test sessions.")

ev = report("metrics")
scores = saved_scores()
if ev is None or not scores:
    st.warning("No evaluation yet. Run `python -m src.evaluate`.", icon=":material/warning:")
    st.stop()
ev = ev.set_index("model")


@st.cache_data(max_entries=40)
def _md5(path, modified_time):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def fresh(name):
    """Evaluate scored the model file as it is now: same contents as in that run (file dates are unreliable)."""
    path = config.SAVED_DIR / f"{name}.joblib"
    if name not in ev.index or name not in scores or not path.exists() or "file_md5" not in ev:
        return False
    return _md5(str(path), path.stat().st_mtime_ns) == ev.at[name, "file_md5"]


stale = [model_label(n) for n in ev.index if not n.endswith("_optuna") and not fresh(n)]
if stale:
    st.warning(
        f"Retrained after the last evaluation, so left out: {', '.join(stale)}. Run `python -m src.evaluate`.",
        icon=":material/warning:",
    )
own = ev[[fresh(n) and not n.endswith("_optuna") for n in ev.index]]
family = own.index.str.split("_").str[0]
picks = [own.cost[family == ws].idxmin() for ws in FAMILIES if (family == ws).any()]
if len(picks) < 2:
    st.info("At least two families need evaluated models to compare.", icon=":material/info:")
    st.stop()

# Fit time comes from the training results, so only where they describe the same model (same test cost)
results = pd.concat([load_results(ws) for ws in FAMILIES])
same = results.reindex(picks)
fit_s = same.fit_s.where(same.cost == ev.cost[picks])
t = (
    ev.loc[picks]
    .assign(fit_s=fit_s, family=[FAMILIES[n.split("_")[0]] for n in picks], name=[model_label(n) for n in picks])
    # Best = lowest test cost; an exact cost tie goes to the higher PR-AUC (better ranking of buyers)
    .sort_values(["cost", "pr_auc"], ascending=[True, False])
    .reset_index()
)


@st.cache_data
def paired_gap(y, a, b, n_boot=1000):
    """Test cost of b minus a, with a 95% interval. Both models are scored on the same resampled sessions, so the
    interval is narrower and fairer than comparing two separate intervals."""
    per_session = lambda p: config.C_FN * (y & ~p) + config.C_FP * (~y & p)  # noqa: E731
    d = per_session(b).astype(int) - per_session(a).astype(int)
    rng = np.random.default_rng(config.SEED)
    boots = [d[rng.integers(0, len(d), len(d))].sum() for _ in range(n_boot)]
    return int(d.sum()), *np.percentile(boots, [2.5, 97.5])


def predictions(name):
    return scores[name] >= float(scores[f"cut_{name}"])


gaps = pd.DataFrame(
    [
        (r.name, *paired_gap(scores["y"], predictions(t.model[0]), predictions(r.model)))
        for r in t.iloc[1:].itertuples()
    ],
    columns=["name", "gap", "lo", "hi"],
)

# Each model against the best one: tied if the paired 95% interval of the gap includes 0
t = t.merge(gaps[["name", "gap", "lo", "hi"]], on="name", how="left").fillna({"gap": 0, "lo": 0, "hi": 0})
t["verdict"] = np.where(t.index == 0, "Best model", np.where(t.lo <= 0, "Tied with best", "Clearly costs more"))
# Same family order as the precision-recall legend, so each family keeps one colour across the page
family_color = alt.Color("family:N", scale=alt.Scale(domain=list(t.family)), legend=None)
y_axis = alt.Y("name:N", title=None, sort=list(t.name), axis=alt.Axis(labelLimit=250))

# ---------- verdict ----------
best = t.iloc[0]
st.success(
    f"**Best model by test cost: {best['name']}** (cost {best.cost:,.0f}, PR-AUC {best.pr_auc:.3f}, "
    f"recall {best.recall:.1%})",
    icon=":material/trophy:",
)

st.dataframe(
    t.assign(variant=t.model.str.split("_", n=1).str[1].str.replace("_", " "))[
        ["family", "variant", "cost", "pr_auc", "auc", "recall", "precision", "f1", "acc", "threshold", "verdict"]
    ],
    hide_index=True,
    column_config={
        "family": "Family",
        "variant": st.column_config.TextColumn("Best variant", help="The family's lowest-cost tier"),
        "cost": st.column_config.NumberColumn(
            "Cost", format="%d", help=f"{config.C_FN} x buyers missed + {config.C_FP} x wasted offers"
        ),
        "pr_auc": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
        "auc": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
        "recall": st.column_config.NumberColumn("Recall", format="percent"),
        "precision": st.column_config.NumberColumn("Precision", format="percent"),
        "f1": st.column_config.NumberColumn("F1", format="%.4f"),
        "acc": st.column_config.NumberColumn("Accuracy", format="percent"),
        "threshold": st.column_config.NumberColumn("Cut-off", format="%.3f"),
        "verdict": "Verdict",
    },
    alt="Test-set metrics of each family's best variant, best model first",
)
st.caption("Ranked by test cost, then PR-AUC. Verdict: from the paired bootstrap test in section 1.")

# ---------- 1. cost ----------
with st.container(border=True):
    st.subheader("1. Business cost", anchor=False)
    st.caption(
        f"The project's decision metric: {config.C_FN} x buyers missed + {config.C_FP} x wasted offers. "
        "Lower is better. Whiskers: 95% bootstrap interval."
    )
    t["label"] = [f"{r.cost:,.0f}" + (f"  (+{r.gap:,.0f})" if r.gap > 0 else "") for r in t.itertuples()]
    bars = (
        alt.Chart(t)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("cost:Q", title="Test cost"),
            y=y_axis,
            color=family_color,
            tooltip=[
                alt.Tooltip("name:N", title="Model"),
                alt.Tooltip("cost:Q", format=",.0f"),
                alt.Tooltip("gap:Q", title="Extra cost vs best", format="+,.0f"),
                "verdict",
            ],
        )
    )
    whiskers = alt.Chart(t).mark_rule().encode(x="cost_lo:Q", x2="cost_hi:Q", y=y_axis)
    labels = alt.Chart(t).mark_text(align="left", dx=6).encode(x="cost_hi:Q", y=y_axis, text="label:N")
    st.altair_chart(bars + whiskers + labels, alt="Test cost of each family's best model, with 95% intervals")
    st.caption("In brackets: extra cost against the best model.")

    # Forest plot of the paired test: is each model's extra cost real, or could it be chance?
    rest = t.iloc[1:].assign(
        ci=lambda d: [f"{r.gap:+,.0f}  (95%: {r.lo:+,.0f} to {r.hi:+,.0f})" for r in d.itertuples()]
    )
    y_rest = alt.Y("name:N", title=None, sort=list(rest.name), axis=alt.Axis(labelLimit=250))
    tip = [alt.Tooltip("name:N", title="Model"), alt.Tooltip("ci:N", title="Extra cost"), "verdict"]
    st.altair_chart(
        alt.layer(
            alt.Chart().mark_rule(strokeDash=[4, 4], color="gray").encode(x=alt.datum(0)),
            alt.Chart(rest)
            .mark_rule(strokeWidth=3)
            .encode(
                x=alt.X(
                    "lo:Q",
                    title=f"Extra cost compared with {t.name[0]}",
                    # room on the right for the labels
                    scale=alt.Scale(domain=[min(rest.lo.min(), 0) - 300, rest.hi.max() * 1.6], nice=False),
                ),
                x2="hi:Q",
                y=y_rest,
                color=family_color,
                tooltip=tip,
            ),
            alt.Chart(rest)
            .mark_point(size=110, filled=True, opacity=1)
            .encode(x="gap:Q", y=y_rest, color=family_color, tooltip=tip),
            alt.Chart(rest).mark_text(align="left", dx=8, dy=-10).encode(x="hi:Q", y=y_rest, text="ci:N"),
        ),
        alt=f"Extra cost of each model compared with {t.name[0]}, with 95% paired bootstrap intervals",
    )
    st.caption(
        "Paired bootstrap test: both models scored on the same 1,000 resampled test sets. A line crossing the "
        "dashed 0 means the gap could be chance (tied); a line fully right of 0 means the model really costs more."
    )

# ---------- 2. ranking quality ----------
with st.container(border=True):
    st.subheader("2. Ranking quality", anchor=False)
    st.caption(
        "Precision-recall curves: how well each model ranks buyers above non-buyers at every cut-off. Further "
        "to the top right is better; dots mark the cut-off each model uses."
    )
    t["legend"] = [f"{r.name} (PR-AUC {r.pr_auc:.3f})" for r in t.itertuples()]
    curves = []
    for r in t.itertuples():
        precision, recall, _ = precision_recall_curve(scores["y"], scores[r.model])
        keep = np.unique(np.linspace(0, len(recall) - 1, 300).astype(int))  # 300 points draw the same line
        curves.append(pd.DataFrame({"Model": r.legend, "Recall": recall[keep], "Precision": precision[keep]}))
    dots = t.rename(columns={"legend": "Model", "recall": "Recall", "precision": "Precision"})
    color = alt.Color(
        "Model:N", title=None, sort=list(t.legend), legend=alt.Legend(orient="bottom", columns=2, labelLimit=320)
    )
    x = alt.X("Recall:Q", scale=alt.Scale(domain=[0, 1]))
    y = alt.Y("Precision:Q", scale=alt.Scale(domain=[0, 1]))
    st.altair_chart(
        alt.Chart(pd.concat(curves)).mark_line().encode(x=x, y=y, color=color)
        + alt.Chart(dots)
        .mark_point(size=90, filled=True)
        .encode(
            x=x,
            y=y,
            color=color,
            tooltip=[
                "Model",
                alt.Tooltip("threshold:Q", title="Cut-off", format=".3f"),
                alt.Tooltip("Recall:Q", format=".1%"),
                alt.Tooltip("Precision:Q", format=".1%"),
            ],
        ),
        alt="Precision-recall curves of each family's best model, with the cut-off each one uses marked",
    )

# ---------- 3. tie-breakers ----------
with st.container(border=True):
    st.subheader("3. Generalisation and training time", anchor=False)
    st.caption("What separates models that cost about the same: how well they generalise, and how long they take.")
    t["fit_min"] = t.fit_s / 60
    for col, field, title, fmt in zip(
        st.columns(2),
        ["overfit_gap", "fit_min"],
        ["Train - test PR-AUC gap (lower = generalises better)", "Training time, minutes"],
        [".3f", ",.1f"],
    ):
        col.altair_chart(
            alt.Chart(t, title=title)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X(f"{field}:Q", title=None),
                y=y_axis,
                color=family_color,
                tooltip=[alt.Tooltip("name:N", title="Model"), alt.Tooltip(f"{field}:Q", format=fmt)],
            )
            + alt.Chart(t)
            .mark_text(align="left", dx=4)
            .encode(x=f"{field}:Q", y=y_axis, text=alt.Text(f"{field}:Q", format=fmt)),
            alt=f"{title} of each family's best model",
        )
    if t.fit_min.isna().any():
        st.caption("No time bar: that model's training results come from a different run than the one evaluated.")
