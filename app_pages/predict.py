"""Page 2: score one session with a trained model and decide whether to send an offer."""

import random

import numpy as np
import pandas as pd
import streamlit as st

from app_pages.common import load_data, load_model, model_label, saved_models
from src.features import FEATURES, RAW_FEATURES, add_derived_features

MONTHS = {
    "Feb": "February",
    "Mar": "March",
    "May": "May",
    "June": "June",
    "Jul": "July",
    "Aug": "August",
    "Sep": "September",
    "Oct": "October",
    "Nov": "November",
    "Dec": "December",
}  # no Jan or Apr in the data
VISITORS = {"Returning_Visitor": "Returning", "New_Visitor": "New", "Other": "Other"}
PAGES = [("Administrative", "Account pages"), ("Informational", "Info pages"), ("ProductRelated", "Product pages")]
# Shown in friendlier units than the dataset stores: model value = shown value * factor
UNITS = {
    "Administrative_Duration": 60,
    "Informational_Duration": 60,
    "ProductRelated_Duration": 60,  # minutes
    "BounceRates": 0.01,
    "ExitRates": 0.01,
}  # percent

*_, X_test, y_test = load_data()


def load_random_session():
    st.session_state.idx = random.randrange(len(X_test))
    s = X_test.iloc[[st.session_state.idx]].to_dict("records")[0]  # plain Python values, not numpy scalars
    st.session_state.update(
        s,
        SpecialDay=round(s["SpecialDay"] * 20) / 20,
        Weekend=bool(s["Weekend"]),
        **{f"{c}_shown": round(s[c] / f, 2) for c, f in UNITS.items()},
    )


saved = saved_models()
if not saved:
    st.error("No trained model found. Run `python -m src.train` first.", icon=":material/error:")
    st.stop()
if "idx" not in st.session_state:
    load_random_session()

with st.sidebar:
    name = st.selectbox(
        "Model",
        saved,
        format_func=model_label,
        key="model",
        index=saved.index("m1_tuned") if "m1_tuned" in saved else 0,
    )
    model = load_model(name)
    has_probability = hasattr(model, "predict_proba")
    cutoff = float(model.best_threshold_)

st.title("Will this visitor buy?", anchor=False)
st.caption(
    "Score a finished website session, e.g. to decide who gets a retargeting offer. Data: Online Shoppers (simulated)."
)

form, result = st.columns([3, 2], gap="large")

with form:
    st.button("Load a random real session", on_click=load_random_session, icon=":material/shuffle:")

    with st.container(border=True):
        st.subheader("Visit", anchor=False)
        st.segmented_control("Visitor", list(VISITORS), format_func=VISITORS.get, key="VisitorType", required=True)
        a, b = st.columns(2, vertical_alignment="bottom")
        a.selectbox("Month", list(MONTHS), format_func=MONTHS.get, key="Month")
        b.toggle("Weekend", key="Weekend")
        st.slider(
            "Closeness to a special day",
            0.0,
            1.0,
            step=0.05,
            key="SpecialDay",
            help="0 = no special day nearby, 1 = on the day itself (e.g. Valentine's or Mother's Day).",
        )

    with st.container(border=True):
        st.subheader("Pages viewed", anchor=False)
        for col, label in PAGES:
            a, b = st.columns(2)
            a.number_input(label, min_value=0, step=1, key=col)
            b.number_input("Time spent (minutes)", min_value=0.0, step=0.5, format="%.1f", key=f"{col}_Duration_shown")

    with st.container(border=True):
        st.subheader("Engagement", anchor=False)
        a, b, c = st.columns(3)
        a.number_input(
            "Bounce rate (%)",
            0.0,
            100.0,
            step=0.5,
            format="%.1f",
            key="BounceRates_shown",
            help="Share of visitors who left after viewing only the page they landed on.",
        )
        b.number_input(
            "Exit rate (%)",
            0.0,
            100.0,
            step=0.5,
            format="%.1f",
            key="ExitRates_shown",
            help="Share of views of these pages that were the last in a session.",
        )
        c.number_input(
            "Page value",
            min_value=0.0,
            step=1.0,
            format="%.1f",
            key="PageValues",
            help="Average value of the pages viewed, based on past sessions that ended in a purchase.",
        )

shown = {c: st.session_state[f"{c}_shown"] * f for c, f in UNITS.items()}
session = pd.DataFrame([{k: shown.get(k, st.session_state.get(k)) for k in RAW_FEATURES}])
session = session.astype(X_test[RAW_FEATURES].dtypes.to_dict())
# One predict call: this session as entered, plus the same session at a range of page values
values = np.linspace(0, X_test.PageValues.quantile(0.99), 40)
what_if = pd.concat([session, session.loc[[0] * len(values)].assign(PageValues=values)], ignore_index=True)

# Prepare features for prediction
X_input = add_derived_features(what_if)[FEATURES]

# Support both probability and decision score
if has_probability:
    scores = model.predict_proba(X_input)[:, 1]
else:
    scores = model.decision_function(X_input)

p = float(scores[0])

# Use the actual trained model's prediction
prediction = int(model.predict(X_input.iloc[[0]])[0])


with result, st.container(border=True):

    # Display prediction according to model type
    if has_probability:
        st.metric("Chance of buying", f"{p:.1%}")
        st.progress(float(np.clip(p, 0, 1)))

        st.caption(
            f"Decision threshold: {cutoff:.4f}"
        )

    else:
        st.metric("SVM Decision Score", f"{p:.4f}")

        st.caption(
            f"Decision threshold: {cutoff:.4f}"
        )

        st.caption(
            "This SVM produces a decision score "
            "instead of a purchase probability."
        )

    # Final prediction from the trained model
    if prediction == 1:

        st.success(
            "The model predicts that this visitor will buy.",
            title="Send the offer",
            icon=":material/campaign:"
        )

    else:

        st.info(
            "The model predicts that this visitor will not buy.",
            title="Don't send an offer",
            icon=":material/do_not_disturb_on:"
        )

    # Actual result of the original session
    bought = y_test.iloc[st.session_state.idx]

    st.caption(
        f"The real session you loaded "
        f"{'**bought**' if bought else '**did not buy**'} "
        f"(before any edits)."
    )

    # What-if analysis
    st.subheader(
        "What if the page value changed?",
        anchor=False
    )

    if has_probability:

        chart_data = pd.DataFrame({
            "Page value": values,
            "Chance of buying (%)": scores[1:] * 100
        })

        st.line_chart(
            chart_data,
            x="Page value",
            y="Chance of buying (%)",
            height=260
        )

    else:

        chart_data = pd.DataFrame({
            "Page value": values,
            "Decision score": scores[1:],
            "Decision threshold": np.full(
                len(values), cutoff
            )
        })

        st.line_chart(
            chart_data,
            x="Page value",
            y=["Decision score", "Decision threshold"],
            height=260
        )

    st.caption(
        "Learned from past sessions: an association, "
        "not proof that a higher page value causes a sale."
    )
