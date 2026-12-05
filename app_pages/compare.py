"""Page 4: the four model families side by side on the test set, to shortlist the model the project recommends."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve

from app_pages.common import EVAL_DIR, FAMILIES, load_results, model_label, report, saved_scores
from src import config

st.title("Compare families", anchor=False)
st.caption(
    "Each family's best model (lowest test cost among its base, tuned and ensemble tiers), scored on the same "
    "30,000 held-out sessions in one run of `python -m src.evaluate`."
)

ev = report("metrics")
scores = saved_scores()
if ev is None or not scores:
    st.warning("No evaluation yet. Run `python -m src.evaluate`.", icon=":material/warning:")
    st.stop()
ev = ev.set_index("model")
evaluated_at = (EVAL_DIR / "metrics.csv").stat().st_mtime


def fresh(name):
    """Evaluate scored the model file as it is now: the file has not been retrained since that run."""
    path = config.SAVED_DIR / f"{name}.joblib"
    return name in ev.index and name in scores and path.exists() and path.stat().st_mtime < evaluated_at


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
    .sort_values("cost")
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

# ---------- takeaway ----------
best, worst = t.iloc[0], t.iloc[-1]
runner = gaps.iloc[0]
facts = [
    f"**Lowest test cost: {best['name']}**, {best.cost:,.0f} "
    f"(95% interval {best.cost_lo:,.0f} to {best.cost_hi:,.0f}).",
    f"It costs {1 - best.cost / worst.cost:.0%} less than the highest-cost family's best, {worst['name']} "
    f"({worst.cost:,.0f}).",
    (
        f"Against the runner-up, {runner['name']}, the gap is {runner.gap:,.0f}, with a 95% interval of "
        f"{runner.lo:,.0f} to {runner.hi:,.0f}: "
        + (
            "it includes 0, so the test set cannot tell the two apart."
            if runner.lo <= 0
            else "it stays above 0, so the lead is unlikely to be chance."
        )
    ),
    f"Highest PR-AUC (ranking buyers above non-buyers): {t.loc[t.pr_auc.idxmax(), 'name']}, {t.pr_auc.max():.4f}.",
]
st.success("\n".join(f"- {f}" for f in facts), icon=":material/flag:")

# ---------- metrics ----------
with st.container(border=True):
    st.subheader("Performance metrics", anchor=False)
    st.dataframe(
        t[["name", "pr_auc", "auc", "recall", "precision", "f1", "acc", "cost", "threshold", "overfit_gap", "fit_s"]],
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
            "overfit_gap": st.column_config.NumberColumn(
                "Train - test gap", format="%.4f", help="Train PR-AUC minus test PR-AUC; large = memorised"
            ),
            "fit_s": st.column_config.NumberColumn("Fit time (s)", format="%.0f"),
        },
        alt="Test-set metrics of each family's best model, lowest cost first",
    )
    cols = st.columns(2)
    for i, (metric, title, fmt) in enumerate(
        [
            ("cost", "Cost (lower is better)", ",.0f"),
            ("pr_auc", "PR-AUC (higher is better)", ".4f"),
            ("recall", "Recall: buyers caught", ".1%"),
            ("precision", "Precision: offers that reach a buyer", ".1%"),
        ]
    ):
        y = alt.Y("name:N", title=None, sort=list(t.name))
        bars = (
            alt.Chart(t, title=title)
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                x=alt.X(f"{metric}:Q", title=None, scale=alt.Scale(zero=metric == "cost")),
                y=y,
                color=alt.Color("family:N", legend=None),
                tooltip=[
                    alt.Tooltip("name:N", title="Model"),
                    alt.Tooltip(f"{metric}:Q", format=fmt),
                    alt.Tooltip(f"{metric}_lo:Q", title="95% low", format=fmt),
                    alt.Tooltip(f"{metric}_hi:Q", title="95% high", format=fmt),
                ],
            )
        )
        whiskers = alt.Chart(t).mark_rule(color="black").encode(x=f"{metric}_lo:Q", x2=f"{metric}_hi:Q", y=y)
        cols[i % 2].altair_chart(bars + whiskers, alt=f"{title} of each family's best model, with 95% intervals")
    st.caption(
        "Models are listed lowest cost first. Black whiskers: 95% bootstrap intervals (1,000 resamples of the test "
        "sessions)."
    )

# ---------- paired test ----------
with st.container(border=True):
    st.subheader("Statistical significance test", anchor=False)
    st.caption(
        f"Extra cost of each model compared with {best['name']}, on the same 1,000 resampled test sets. If the 95% "
        "interval includes 0, the difference could be chance."
    )
    gaps["verdict"] = np.where(gaps.lo > 0, "Clearly costs more", "Could be chance")
    st.dataframe(
        gaps,
        hide_index=True,
        column_config={
            "name": "Model",
            "gap": st.column_config.NumberColumn("Extra cost", format="%+,d"),
            "lo": st.column_config.NumberColumn("95% low", format="%+,.0f"),
            "hi": st.column_config.NumberColumn("95% high", format="%+,.0f"),
            "verdict": "Verdict",
        },
        alt=f"Paired bootstrap cost gap of each model against {best['name']}",
    )

# ---------- precision-recall ----------
with st.container(border=True):
    st.subheader("Precision-recall curves", anchor=False)
    lines = []
    for r in t.itertuples():
        precision, recall, _ = precision_recall_curve(scores["y"], scores[r.model])
        keep = np.unique(np.linspace(0, len(recall) - 1, 300).astype(int))  # 300 points draw the same line
        lines.append(pd.DataFrame({"Model": r.name, "Recall": recall[keep], "Precision": precision[keep]}))
    dots = t.rename(columns={"name": "Model", "recall": "Recall", "precision": "Precision"})
    color = alt.Color("Model:N", title=None, sort=list(t.name))
    st.altair_chart(
        alt.Chart(pd.concat(lines))
        .mark_line()
        .encode(
            x=alt.X("Recall:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Precision:Q", scale=alt.Scale(domain=[0, 1])),
            color=color,
        )
        + alt.Chart(dots)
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
        alt="Precision-recall curves of each family's best model, with the cut-off each one uses marked",
    )
    st.caption(
        "A curve further to the top right is better at every cut-off. Dots mark the cut-off each model uses, chosen "
        "on the validation set for the lowest cost."
    )

# ---------- robustness ----------
sub = report("subgroups")
ensembles = [f"{ws}_ensemble" for ws in FAMILIES if fresh(f"{ws}_ensemble")]
if sub is not None and ensembles:
    with st.container(border=True):
        st.subheader("Subgroup analysis", anchor=False)
        st.caption("The ensemble of each family, scored separately inside each group of test sessions.")
        measures = {
            "pr_auc": ("PR-AUC", ".3f"),
            "missed_buyer_rate": ("Buyers missed", ".0%"),
            "wasted_offer_rate": ("Non-buyers sent an offer", ".0%"),
        }
        metric = st.segmented_control(
            "Measure",
            list(measures),
            format_func=lambda m: measures[m][0],
            default="pr_auc",
            key="compare_measure",
            required=True,
        )
        label, fmt = measures[metric]
        s = sub[sub.model.isin(ensembles)].assign(family=lambda d: d.model.str[:2].map(FAMILIES))
        better_high = metric == "pr_auc"
        shade = (s[metric] - s[metric].min()) / (s[metric].max() - s[metric].min())
        s["ink"] = np.where((shade if better_high else 1 - shade) > 0.55, "white", "black")  # readable on dark cells
        # One heatmap with "segment · group" rows: splitting a layered chart into rows trips a Vega-Lite bug
        s["row"] = s.segment + " · " + s.group
        base = alt.Chart().encode(
            x=alt.X("family:N", title=None, sort=list(FAMILIES.values()), axis=alt.Axis(orient="top", labelAngle=0)),
            y=alt.Y("row:N", title=None, sort=list(s.row.unique()), axis=alt.Axis(labelLimit=300)),
        )
        st.altair_chart(
            alt.layer(
                base.mark_rect().encode(
                    color=alt.Color(
                        f"{metric}:Q", title=label, scale=alt.Scale(scheme="blues", reverse=not better_high)
                    ),
                    tooltip=[
                        "family",
                        "segment",
                        "group",
                        "sessions",
                        alt.Tooltip(f"{metric}:Q", title=label, format=fmt),
                    ],
                ),
                base.mark_text(fontSize=12).encode(
                    text=alt.Text(f"{metric}:Q", format=fmt),
                    # A condition, not a second colour field: a field would clash with the cells' colour scale
                    color=alt.condition("datum.ink == 'white'", alt.value("white"), alt.value("black")),
                ),
                data=s,
            ),
            alt=f"{label} of each family's ensemble in each visitor group",
        )
        small = s.drop_duplicates("group").query("sessions < 1000")
        if not small.empty:
            st.caption(f"Groups with under 1,000 test sessions ({', '.join(small.group)}) give less certain numbers.")
