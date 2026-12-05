"""Page 1: the dataset every model trains on. Two views: a data summary, and the purchase behaviour charts."""

import math
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from scipy.stats import chi2_contingency

from app_pages.common import load_data
from src import config
from src.data import load_sessions
from src.features import DERIVED, RAW_FEATURES

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
OUTCOMES = ["Bought", "Did not buy"]  # fixed order, so every chart colours the two outcomes the same way
MEANINGS = {
    "Administrative": "Account / admin pages viewed",
    "Administrative_Duration": "Seconds on account / admin pages",
    "Informational": "Information pages viewed (e.g. contact, shipping)",
    "Informational_Duration": "Seconds on information pages",
    "ProductRelated": "Product pages viewed",
    "ProductRelated_Duration": "Seconds on product pages",
    "BounceRates": "Average bounce rate of the pages viewed",
    "ExitRates": "Average exit rate of the pages viewed",
    "PageValues": "Average value of the pages viewed, from past purchases",
    "SpecialDay": "Closeness to a special day such as Valentine's Day (0 to 1)",
    "Weekend": "1 if the visit was on a weekend",
    "Month": "Month of the visit",
    "VisitorType": "Returning, new or other visitor",
    "total_pages": "All pages viewed",
    "total_duration": "Seconds on all pages",
    "avg_time_per_product_page": "Product seconds / (product pages + 1)",
    "product_page_ratio": "Product pages / (all pages + 1)",
    "exit_bounce_gap": "Exit rate minus bounce rate",
    "engagement_score": "Product pages × product seconds / (bounce rate + 1)",
}


def fmt(v):
    """Short axis label: 1,170 / 26.3 / 0.017."""
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:.3g}"


def kind(col):
    if not pd.api.types.is_numeric_dtype(col):
        return "Categorical"
    return "Binary" if col.nunique() == 2 else "Numeric"


def box_stats(feature, max_points=150):
    """Box plot numbers per outcome, computed here so the browser gets a few rows instead of 200k values.

    Whiskers reach the furthest value within 1.5 × IQR of the box (the standard Tukey rule); values beyond them are
    outliers. Only a random sample of max_points outliers per outcome is drawn, to keep the chart light.
    """
    stats, points = [], []
    for outcome in OUTCOMES:
        v = data.loc[data.Bought == outcome, feature]
        q1, median, q3 = v.quantile([0.25, 0.5, 0.75])
        fence = 1.5 * (q3 - q1)
        lo, hi = v[v >= q1 - fence].min(), v[v <= q3 + fence].max()
        out = v[(v < lo) | (v > hi)]
        share = len(out) / len(v)
        stats.append(dict(Bought=outcome, q1=q1, median=median, q3=q3, lo=lo, hi=hi, outliers=share))
        sample = out.sample(min(max_points, len(out)), random_state=config.SEED)
        points.append(pd.DataFrame({"Bought": outcome, "value": sample.to_numpy()}))
    return pd.DataFrame(stats), pd.concat(points)


def box_plot(feature):
    stats, points = box_stats(feature)
    color = alt.Color("Bought:N", scale=alt.Scale(domain=OUTCOMES), legend=None)
    y = alt.Y("Bought:N", title=None, sort=OUTCOMES)
    base = alt.Chart(stats).encode(y=y, color=color)
    whiskers = base.mark_rule().encode(x=alt.X("lo:Q", title=feature), x2="hi:Q")
    box = base.mark_bar(size=24).encode(
        x="q1:Q",
        x2="q3:Q",
        tooltip=[
            "Bought",
            alt.Tooltip("median:Q", format=",.3~g", title="Median"),
            alt.Tooltip("q1:Q", format=",.3~g", title="25th percentile"),
            alt.Tooltip("q3:Q", format=",.3~g", title="75th percentile"),
            alt.Tooltip("outliers:Q", format=".1%", title="Outliers"),
        ],
    )
    median = base.mark_tick(color="white", size=24, thickness=2).encode(x="median:Q")
    dots = alt.Chart(points).mark_point(size=14, opacity=0.35).encode(x="value:Q", y=y, color=color)
    return (whiskers + box + median + dots).properties(height=150), stats.set_index("Bought")


def key_features(n=6):
    """Top-n numeric features by permutation importance averaged over the saved ensemble models, and whether that
    ranking exists (it is written by `python -m src.evaluate`). Categorical ones are skipped: no box plot."""
    path = Path("reports/evaluation/importance.csv")
    if not path.exists():
        return [
            "PageValues",
            "BounceRates",
            "ExitRates",
            "ProductRelated",
            "ProductRelated_Duration",
            "SpecialDay",
        ], False
    imp = pd.read_csv(path).groupby("feature").importance.mean().sort_values(ascending=False)
    return [f for f in imp.index if f in X.columns and kind(X[f]) == "Numeric"][:n], True


@st.cache_data(show_spinner="Computing correlations...")
def correlations():
    """Spearman correlations of the numeric features with each other and with the target. Spearman (rank-based)
    rather than Pearson because most features are heavily skewed with long tails."""
    X, y, *_ = load_data()
    return X.select_dtypes("number").assign(**{config.TARGET: y}).corr(method="spearman")


def diverging(field, title):
    """Correlation colours for -1..1: matplotlib's "coolwarm" (blue = -1, grey = 0, red = +1). Vega has no coolwarm
    scheme, so these are 9 colours sampled evenly from matplotlib's colormap."""
    coolwarm = ["#3b4cc0", "#6282ea", "#8db0fe", "#b9d0f9", "#dddcdc", "#f5c4ac", "#f4987a", "#dd5f4b", "#b40426"]
    stops = [-1 + i / 4 for i in range(9)]
    return alt.Color(f"{field}:Q", title=title, scale=alt.Scale(domain=stops, range=coolwarm))


def outcome_color():
    return alt.Color("Bought:N", title=None, scale=alt.Scale(domain=OUTCOMES), legend=alt.Legend(orient="bottom"))


def stacked_bars(col, title, sort):
    """Sessions per group split by outcome, with the group's purchase rate printed on top of each bar.
    Returns the chart and the purchase rate per group (for the headline)."""
    g = data.groupby([col, "Bought"]).size().rename("sessions").reset_index()
    g["share"] = g.sessions / g.groupby(col).sessions.transform("sum")
    rate = g[g.Bought == "Bought"].set_index(col).share.rename("rate")
    totals = g.groupby(col).sessions.sum().rename("total").to_frame().join(rate).reset_index()
    x = alt.X(f"{col}:N", title=None, sort=sort, axis=alt.Axis(labelAngle=0))
    bars = (
        alt.Chart(g)
        .mark_bar()
        .encode(
            x=x,
            y=alt.Y("sessions:Q", title="Sessions"),
            color=outcome_color(),
            order=alt.Order("Bought:N"),
            tooltip=[
                alt.Tooltip(f"{col}:N", title=title),
                "Bought",
                alt.Tooltip("sessions:Q", format=","),
                alt.Tooltip("share:Q", format=".1%", title="Share of group"),
            ],
        )
    )
    labels = (
        alt.Chart(totals)
        .mark_text(dy=-8, fontWeight="bold")
        .encode(x=x, y="total:Q", text=alt.Text("rate:Q", format=".0%"))
    )
    return bars + labels, rate


DROPPED = ["OperatingSystems", "Browser", "Region", "TrafficType"]  # see src/features.py
WHY_ADDED = {
    "total_pages": "Overall browsing depth in one number",
    "total_duration": "Overall time spent in one number",
    "avg_time_per_product_page": "Reading products closely vs skimming them",
    "product_page_ratio": "How focused the visit is on products rather than account / info pages",
    "exit_bounce_gap": "Large when the visitor explored several pages before leaving",
    "engagement_score": "Many product pages, long time and low bounce together: a shopping session",
}


@st.cache_data(show_spinner="Reading the columns left out of the models...")
def dropped_columns():
    """Purchase rate per code of each left-out column, on the same 200k-session sample (same seed) the models use,
    and Cramer's V (0 = unrelated to buying, 1 = decides it) for those and the kept categorical columns."""
    df = load_sessions()
    rates = pd.concat(
        df.groupby(col)[config.TARGET].agg(rate="mean", sessions="size").reset_index(names="code").assign(column=col)
        for col in DROPPED
    )
    rates["code"] = rates.code.astype(str)
    rows = []
    for col in DROPPED + ["Weekend", "VisitorType", "Month"]:
        table = pd.crosstab(df[col], df[config.TARGET])
        v = (chi2_contingency(table)[0] / (len(df) * (min(table.shape) - 1))) ** 0.5
        rows.append({"column": col, "groups": len(table), "v": v, "decision": "Removed" if col in DROPPED else "Kept"})
    return rates, pd.DataFrame(rows).sort_values("v"), {col: df[col].nunique() for col in DROPPED}


X, y, n_train, X_test, _ = load_data()
data = X.assign(**{config.TARGET: y}, Bought=y.map({1: "Bought", 0: "Did not buy"}))

st.title("Dataset", anchor=False)
st.caption(f"Online Shoppers Purchasing Intention · {len(X):,}-session sample · target: did the session buy?")

with st.container(horizontal=True):
    st.metric("Sessions", f"{len(X):,}", border=True)
    st.metric("Buyers", f"{y.mean():.1%}", border=True)
    st.metric("Features", f"{len(RAW_FEATURES)} raw + {len(DERIVED)} engineered", border=True)
    n_val = math.ceil(config.VAL_SIZE * n_train)  # held out of the training rows in src/train.py
    st.metric("Train / validation / test", f"{n_train - n_val:,} / {n_val:,} / {len(X_test):,}", border=True)

view = st.segmented_control(
    "View",
    ["Summary", "Purchase behaviour", "What drives purchases", "Feature selection"],
    default="Summary",
    key="dataset_view",
    required=True,
)

if view == "Summary":
    kinds = {c: kind(X[c]) for c in X.columns}
    with st.container(horizontal=True):
        st.metric("Missing values", f"{int(X.isna().sum().sum()):,}", border=True)
        st.metric("Duplicate rows", f"{int(X.duplicated().sum()):,}", border=True)
        st.metric("Numeric features", sum(k == "Numeric" for k in kinds.values()), border=True)
        st.metric("Binary / categorical", sum(k != "Numeric" for k in kinds.values()), border=True)

    with st.container(border=True):
        st.subheader("Feature summary", anchor=False)
        numeric = [c for c in X.columns if kinds[c] != "Categorical"]
        summary = pd.DataFrame(
            {
                "Feature": X.columns,
                "Group": ["Raw" if c in RAW_FEATURES else "Engineered" for c in X.columns],
                "Type": [kinds[c] for c in X.columns],
                "Missing": X.isna().sum().to_numpy(),
                "Unique values": X.nunique().to_numpy(),
                "Zeros": [(X[c] == 0).mean() if c in numeric else None for c in X.columns],
                "Min": [X[c].min() if c in numeric else None for c in X.columns],
                "Median": [X[c].median() if c in numeric else None for c in X.columns],
                "Max": [X[c].max() if c in numeric else None for c in X.columns],
                "Most common": [X[c].mode()[0] if c not in numeric else None for c in X.columns],
                "Meaning": [MEANINGS.get(c, "") for c in X.columns],
            }
        )
        st.dataframe(
            summary,
            hide_index=True,
            column_config={
                "Missing": st.column_config.NumberColumn(format="%d"),
                "Unique values": st.column_config.NumberColumn(format="localized"),
                "Zeros": st.column_config.NumberColumn(format="percent", help="Share of sessions where it is 0"),
                "Min": st.column_config.NumberColumn(format="compact"),
                "Median": st.column_config.NumberColumn(format="compact"),
                "Max": st.column_config.NumberColumn(format="compact"),
            },
            alt="One row per feature: group, type, missing values, unique values and value range",
        )
        st.caption("Anonymous ID-code columns (OperatingSystems, Browser, Region, TrafficType) are not used.")

    with st.container(border=True):
        st.subheader("What separates buyers from non-buyers", anchor=False)
        top, ranked = key_features()
        # The six numeric features the models rely on most (permutation importance, averaged over the four
        # ensemble models in reports/evaluation/importance.csv); a fixed list if `src.evaluate` has not run.
        st.caption("Top 6 features by model importance · box = middle 50% · white line = median · dots = outliers")
        for row in range(0, len(top), 3):
            for col, feature in zip(st.columns(3), top[row : row + 3]):
                with col, st.container(border=True, height="stretch"):
                    chart, s = box_plot(feature)
                    st.markdown(
                        f"**{top.index(feature) + 1}. {feature}**  \n"
                        f":orange-badge[Bought: {fmt(s.at['Bought', 'median'])}] "
                        f":blue-badge[Not: {fmt(s.at['Did not buy', 'median'])}]",
                        help=MEANINGS.get(feature),
                    )
                    st.altair_chart(chart, alt=f"Box plot of {feature} for buyers and non-buyers")

    with st.expander("Sample sessions", icon=":material/table_rows:"):
        st.dataframe(data.head(100), hide_index=True, alt="First 100 sessions of the sample")

elif view == "Purchase behaviour":
    data["Day"] = data.Weekend.map({0: "Weekday", 1: "Weekend"})
    day_chart, day = stacked_bars("Day", "Day", ["Weekday", "Weekend"])
    visitor_chart, visitor = stacked_bars("VisitorType", "Visitor type", "-y")
    month_chart, month = stacked_bars("Month", "Month", MONTH_ORDER)

    with st.container(horizontal=True):
        st.metric(f"Best visitor type: {visitor.idxmax()}", f"{visitor.max():.1%}", border=True)
        st.metric(f"Best month: {month.idxmax()}", f"{month.max():.1%}", border=True)
        gap = (day["Weekend"] - day["Weekday"]) * 100  # percentage points, not a relative %
        st.metric("Weekend purchase rate", f"{day['Weekend']:.1%}", f"{gap:+.1f} pts vs weekday", border=True)
    st.caption("Bar labels = purchase rate of that group")

    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.subheader("Revenue distribution", anchor=False)
        outcome = data.Bought.value_counts().reindex(OUTCOMES).rename("sessions").reset_index()
        outcome["share"] = outcome.sessions / outcome.sessions.sum()
        donut = alt.Chart(outcome).encode(
            theta=alt.Theta("sessions:Q", stack=True),
            color=outcome_color(),
            tooltip=["Bought", alt.Tooltip("sessions:Q", format=","), alt.Tooltip("share:Q", format=".1%")],
        )
        st.altair_chart(
            donut.mark_arc(innerRadius=60, outerRadius=110)
            + donut.mark_text(radius=135, fontSize=15, fontWeight="bold").encode(
                text=alt.Text("share:Q", format=".1%")
            ),
            alt="Share of sessions that ended in a purchase",
        )

    with right, st.container(border=True, height="stretch"):
        st.subheader("Revenue by weekday vs weekend", anchor=False)
        st.altair_chart(day_chart, alt="Sessions on weekdays and weekends, split by purchase")

    left, right = st.columns(2)
    with left, st.container(border=True, height="stretch"):
        st.subheader("Revenue by visitor type", anchor=False)
        st.altair_chart(visitor_chart, alt="Sessions per visitor type, split by purchase")

    with right, st.container(border=True, height="stretch"):
        st.subheader("Revenue by month", anchor=False)
        st.altair_chart(month_chart, alt="Sessions per month, split by purchase")

elif view == "What drives purchases":
    corr = correlations()
    left, right = st.columns(2)

    with left, st.container(border=True, height="stretch"):
        st.subheader("Correlation with purchase", anchor=False)
        target = corr[config.TARGET].drop(config.TARGET).rename("corr").rename_axis("feature").reset_index()
        st.altair_chart(
            alt.Chart(target)
            .mark_bar()
            .encode(
                x=alt.X("corr:Q", title="Spearman correlation with purchase", scale=alt.Scale(domain=[-0.6, 0.6])),
                y=alt.Y("feature:N", title=None, sort="-x"),
                # solid colour by direction: weak correlations would look almost white on the -1..1 scale
                color=alt.condition(alt.datum.corr > 0, alt.value("#E69F00"), alt.value("#0072B2")),
                tooltip=["feature", alt.Tooltip("corr:Q", format="+.3f", title="Correlation")],
            )
            .properties(height=420),
            alt="Correlation of each numeric feature with purchase",
        )
        st.caption("Orange = higher value, more buying · blue = higher value, less buying")

    with right, st.container(border=True, height="stretch"):
        st.subheader("What the models rely on", anchor=False)
        path = Path("reports/evaluation/importance.csv")
        if path.exists():
            imp = pd.read_csv(path).groupby("feature").importance.mean().sort_values(ascending=False).head(10)
            st.altair_chart(
                alt.Chart(imp.rename_axis("feature").reset_index())
                .mark_bar()
                .encode(
                    x=alt.X("importance:Q", title="Drop in PR-AUC when shuffled"),
                    y=alt.Y("feature:N", title=None, sort="-x"),
                    tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")],
                )
                .properties(height=420),
                alt="Top 10 features by permutation importance, averaged over the four models",
            )
            st.caption("Permutation importance, averaged over the four ensemble models")
        else:
            st.info("Run `python -m src.evaluate` to compute feature importance.", icon=":material/info:")

    with st.container(border=True):
        st.subheader("Correlation between features", anchor=False)
        pairs = corr.rename_axis("a").reset_index().melt("a", var_name="b", value_name="corr")
        order = list(corr.columns)
        st.altair_chart(
            alt.Chart(pairs)
            .mark_rect()
            .encode(
                x=alt.X("a:N", title=None, sort=order, axis=alt.Axis(labelAngle=-45)),
                y=alt.Y("b:N", title=None, sort=order),
                color=diverging("corr", "Correlation"),
                tooltip=[
                    alt.Tooltip("a:N", title="Feature"),
                    alt.Tooltip("b:N", title="vs"),
                    alt.Tooltip("corr:Q", format="+.2f", title="Correlation"),
                ],
            )
            .properties(height=520),
            alt="Heatmap of Spearman correlations between all numeric features and purchase",
        )
        st.caption("Dark squares = features that move together (redundant information)")


else:  # Feature selection
    rates, association, n_codes = dropped_columns()
    with st.container(horizontal=True):
        st.metric("Raw features", len(RAW_FEATURES) + len(DROPPED), border=True)
        st.metric("Removed", f"-{len(DROPPED)}", border=True)
        st.metric("Engineered", f"+{len(DERIVED)}", border=True)
        st.metric("Used by the models", len(RAW_FEATURES) + len(DERIVED), border=True)

    with st.container(border=True):
        st.subheader("Removed: anonymous ID codes", anchor=False)
        st.caption(
            "OperatingSystems, Browser, Region and TrafficType are numbers standing for unnamed categories. If a code "
            "told us something about buying, its purchase rate would stand out from the overall rate (dashed line). "
            f"One-hot encoded, they would add {sum(n_codes.values())} columns. Codes with under 500 sessions are left "
            "out of the charts: their rates are noise."
        )
        overall = y.mean()
        cols = st.columns(2)
        for i, col in enumerate(DROPPED):
            part = rates[(rates.column == col) & (rates.sessions >= 500)]  # tiny codes give noisy rates
            x = alt.X("code:N", title=f"{col} code", sort=sorted(part.code, key=int), axis=alt.Axis(labelAngle=0))
            cols[i % 2].altair_chart(
                alt.Chart(part, title=col)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=x,
                    y=alt.Y(
                        "rate:Q", title="Purchase rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.3])
                    ),
                    tooltip=["code", alt.Tooltip("rate:Q", format=".1%"), alt.Tooltip("sessions:Q", format=",")],
                )
                + alt.Chart(pd.DataFrame({"rate": [overall]})).mark_rule(strokeDash=[4, 4]).encode(y="rate:Q"),
                alt=f"Purchase rate for each {col} code, against the overall rate",
            )
        st.dataframe(
            association,
            hide_index=True,
            column_config={
                "column": "Column",
                "groups": "Codes / groups",
                "v": st.column_config.ProgressColumn(
                    "Association with buying (Cramer's V)",
                    format="%.3f",
                    min_value=0,
                    max_value=0.2,
                    help="0 = buying rate is the same in every group; higher = the groups buy differently",
                ),
                "decision": "Decision",
            },
            alt="Association of each categorical column with buying, removed ID columns against kept columns",
        )
        st.caption(
            "Region, TrafficType and OperatingSystems carry almost no signal. Browser carries a weak one, coming from "
            "a few rare codes (6 and 7, about 3% of sessions); it was still removed because its 11 unnamed codes "
            "cannot be interpreted or acted on. Weekend scores lower but is kept: one clear yes / no column. Month "
            "and VisitorType are clearly related to buying."
        )

    with st.container(border=True):
        st.subheader("Added: engineered features", anchor=False)
        st.caption("Computed from the other columns of the same session, to give the models a clearer signal.")
        path = Path("reports/evaluation/importance.csv")
        rank = (
            pd.read_csv(path).groupby("feature").importance.mean().rank(ascending=False).astype(int)
            if path.exists()
            else pd.Series(dtype=int)
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Feature": DERIVED,
                    "Formula": [MEANINGS[c] for c in DERIVED],
                    "Why it can help": [WHY_ADDED[c] for c in DERIVED],
                    "Median, buyers": [X.loc[y == 1, c].median() for c in DERIVED],
                    "Median, non-buyers": [X.loc[y == 0, c].median() for c in DERIVED],
                    "Importance rank": [rank.get(c) for c in DERIVED],
                }
            ),
            hide_index=True,
            column_config={
                "Median, buyers": st.column_config.NumberColumn(format="%.3g"),
                "Median, non-buyers": st.column_config.NumberColumn(format="%.3g"),
                "Importance rank": st.column_config.NumberColumn(
                    help=f"Out of {len(RAW_FEATURES) + len(DERIVED)} features, by permutation importance averaged "
                    "over the four ensembles (1 = most important)"
                ),
            },
            alt="Engineered features: formula, purpose, medians for buyers and non-buyers, importance rank",
        )
        st.caption(
            "A big gap between the two medians means the feature separates buyers from non-buyers. Importance rank "
            "shows how much the models actually used it."
        )
