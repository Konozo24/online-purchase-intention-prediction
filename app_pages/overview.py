"""Page 1: the dataset every model trains on."""

import altair as alt
import pandas as pd
import streamlit as st

from app_pages.common import load_data
from src import config
from src.features import DERIVED, RAW_FEATURES

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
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

X, y, n_train, X_test, _ = load_data()
data = X.assign(**{config.TARGET: y}, Bought=y.map({1: "Bought", 0: "Did not buy"}))

st.title("Dataset", anchor=False)
st.caption(
    f"Online Shoppers Purchasing Intention (simulated, 1M sessions). Every model uses the same random sample of "
    f"{len(X):,} sessions, seed {config.SEED}. Target: `{config.TARGET}` = the session ended in a purchase."
)

with st.container(horizontal=True):
    st.metric("Sessions", f"{len(X):,}", border=True)
    st.metric("Buyers", f"{y.mean():.1%}", border=True)
    st.metric("Features", f"{len(RAW_FEATURES)} raw + {len(DERIVED)} engineered", border=True)
    st.metric(
        "Train / validation / test", f"{n_train:,} / {len(X) - n_train - len(X_test):,} / {len(X_test):,}", border=True
    )

left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader("Purchase rate by month", anchor=False)
    by_month = data.groupby("Month").agg(rate=(config.TARGET, "mean"), sessions=(config.TARGET, "size")).reset_index()
    st.altair_chart(
        alt.Chart(by_month)
        .mark_bar()
        .encode(
            x=alt.X("Month:N", sort=MONTH_ORDER, title=None),
            y=alt.Y("rate:Q", title="Sessions that bought", axis=alt.Axis(format="%")),
            tooltip=[
                "Month",
                alt.Tooltip("rate:Q", format=".1%", title="Bought"),
                alt.Tooltip("sessions:Q", format=","),
            ],
        ),
        alt="Share of sessions that bought, by month",
    )
with right, st.container(border=True):
    st.subheader("Purchase rate by visitor type", anchor=False)
    by_visitor = (
        data.groupby("VisitorType").agg(rate=(config.TARGET, "mean"), sessions=(config.TARGET, "size")).reset_index()
    )
    st.altair_chart(
        alt.Chart(by_visitor)
        .mark_bar()
        .encode(
            x=alt.X("VisitorType:N", title=None, sort="-y"),
            y=alt.Y("rate:Q", title="Sessions that bought", axis=alt.Axis(format="%")),
            tooltip=[
                "VisitorType",
                alt.Tooltip("rate:Q", format=".1%", title="Bought"),
                alt.Tooltip("sessions:Q", format=","),
            ],
        ),
        alt="Share of sessions that bought, by visitor type",
    )

with st.container(border=True):
    st.subheader("Feature distribution, buyers vs non-buyers", anchor=False)
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and c != "Weekend"]
    a, b = st.columns([2, 1], vertical_alignment="bottom")
    feature = a.selectbox("Feature", numeric, index=numeric.index("PageValues"), key="overview_feature")
    zeros = b.toggle("Include zeros", value=False, key="overview_zeros", help="Many sessions have exactly 0.")
    col = data[[feature, "Bought"]]
    if not zeros:
        col = col[col[feature] != 0]
    edges = pd.cut(col[feature], bins=40)
    hist = (
        col.groupby([edges, "Bought"], observed=True)
        .size()
        .rename("sessions")
        .reset_index()
        .assign(start=lambda d: d[feature].map(lambda i: i.left), end=lambda d: d[feature].map(lambda i: i.right))
        .drop(columns=feature)
    )
    hist["share"] = hist.sessions / hist.groupby("Bought").sessions.transform("sum")  # each group sums to 100%
    st.altair_chart(
        alt.Chart(hist)
        .mark_bar(opacity=0.6, binSpacing=0)
        .encode(
            x=alt.X("start:Q", title=feature),
            x2="end:Q",
            y=alt.Y("share:Q", title="Share of the group", axis=alt.Axis(format="%"), stack=None),
            color=alt.Color("Bought:N", title=None),
            tooltip=["Bought", alt.Tooltip("share:Q", format=".1%"), alt.Tooltip("sessions:Q", format=",")],
        ),
        alt=f"Distribution of {feature} for buyers and non-buyers",
    )
    st.caption(f"{(data[feature] == 0).mean():.0%} of sessions have {feature} = 0. Bars are 40 equal-width bins.")

with st.container(border=True):
    st.subheader("Features", anchor=False)
    st.dataframe(
        pd.DataFrame(
            {
                "Feature": RAW_FEATURES + DERIVED,
                "Type": ["Raw"] * len(RAW_FEATURES) + ["Engineered"] * len(DERIVED),
                "Meaning": [MEANINGS.get(f, "") for f in RAW_FEATURES + DERIVED],
            }
        ),
        hide_index=True,
        alt="Feature list with type and meaning",
    )
    st.caption("OperatingSystems, Browser, Region and TrafficType are not used: they are anonymous ID codes.")

with st.container(border=True):
    st.subheader("Sample sessions", anchor=False)
    st.dataframe(data.head(100), hide_index=True, alt="First 100 sessions of the sample")
