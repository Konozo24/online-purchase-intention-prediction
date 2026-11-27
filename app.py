"""Purchase-intention prototype. Run `python -m src.train` once, then `streamlit run app.py`."""

import random

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.data import split
from src.features import FEATURES, RAW_FEATURES, add_derived_features, build_features

FAMILIES = {"m1": "kNN", "m2": "SVM", "m3": "Neural network", "m4": "Decision trees"}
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

st.set_page_config(page_title="Purchase intention", page_icon=":material/shopping_cart:", layout="wide")


@st.cache_data(show_spinner="Loading sessions...")
def load_sessions():
    X, y = build_features()
    _, X_test, _, y_test = split(X, y)
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model(name):
    return joblib.load(config.SAVED_DIR / f"{name}.joblib")


def load_random_session():
    st.session_state.idx = random.randrange(len(X_test))
    s = X_test.iloc[[st.session_state.idx]].to_dict("records")[0]  # plain Python values, not numpy scalars
    st.session_state.update(
        s,
        SpecialDay=round(s["SpecialDay"] * 20) / 20,
        Weekend=bool(s["Weekend"]),
        **{f"{c}_shown": round(s[c] / f, 2) for c, f in UNITS.items()},
    )


def model_label(name):
    family, tier = name.split("_", 1)
    return f"{FAMILIES.get(family, family)} · {tier}"


X_test, y_test = load_sessions()
saved = sorted(p.stem for p in config.SAVED_DIR.glob("*.joblib"))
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
    if not hasattr(model, "predict_proba"):
        st.warning("This model gives a score, not a chance of buying. Pick another one.", icon=":material/warning:")
        st.stop()
    # The model's own cost-tuned cut-off from train.py, so decisions match the tested results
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
probs = model.predict_proba(add_derived_features(what_if)[FEATURES])[:, 1]
p = probs[0]

with result, st.container(border=True):
    st.metric("Chance of buying", f"{p:.0%}")
    st.progress(float(p))
    if p >= cutoff:
        st.success(
            "Likely enough to buy that an offer is worth sending.", title="Send the offer", icon=":material/campaign:"
        )
    else:
        st.info(
            "Too unlikely to buy for an offer to pay off.",
            title="Don't send an offer",
            icon=":material/do_not_disturb_on:",
        )
    bought = y_test.iloc[st.session_state.idx]
    st.caption(f"The real session you loaded {'**bought**' if bought else '**did not buy**'} (before any edits).")

    st.subheader("What if the page value changed?", anchor=False)
    st.line_chart(
        pd.DataFrame({"Page value": values, "Chance of buying (%)": probs[1:] * 100}),
        x="Page value",
        y="Chance of buying (%)",
        height=260,
        alt="Chance of buying for this session across page values",
    )
    st.caption("Learned from past sessions: an association, not proof that a higher page value causes a sale.")
