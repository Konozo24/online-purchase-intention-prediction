"""Purchase-intention prototype. Run `python -m src.train m1` once, then `streamlit run app.py`."""
import random

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.data import split
from src.features import CODE_COLUMNS, FEATURES, RAW_FEATURES, add_derived_features, build_features

MONTHS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]  # the dataset has no Jan or Apr
NUMBERS = {  # key: (label, step)
    "Administrative": ("Admin pages", 1), "Administrative_Duration": ("Admin time (s)", 10.0),
    "Informational": ("Info pages", 1), "Informational_Duration": ("Info time (s)", 10.0),
    "ProductRelated": ("Product pages", 1), "ProductRelated_Duration": ("Product time (s)", 60.0),
    "BounceRates": ("Bounce rate", 0.01), "ExitRates": ("Exit rate", 0.01), "PageValues": ("Page value", 1.0),
}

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
    st.session_state.update(s, SpecialDay=round(s["SpecialDay"] * 20) / 20, Weekend=bool(s["Weekend"]))


X_test, y_test = load_sessions()
saved = sorted(p.stem for p in config.SAVED_DIR.glob("*.joblib"))
if not saved:
    st.error("No trained model found. Run `python -m src.train m1` first.")
    st.stop()
if "idx" not in st.session_state:
    load_random_session()

with st.sidebar:
    name = st.selectbox("Model", saved, index=saved.index("m1_base") if "m1_base" in saved else 0)
    model = load_model(name)
    # Start at the cost-tuned threshold from train.py; SVMs score on another scale, so clip into the slider range
    tuned = float(np.clip(getattr(model, "best_threshold_", 0.5), 0.01, 0.99))
    threshold = st.slider("Flag sessions at or above", 0.01, 0.99, round(tuned, 2), 0.01, key=f"threshold_{name}")

st.title("Will this visitor buy?")
st.caption("Online Shoppers (simulated): score a session when it ends, e.g. to decide who gets a retargeting offer.")

form, result = st.columns([3, 2])

with form, st.container(border=True):
    st.button("Load a random real session", on_click=load_random_session, icon=":material/shuffle:", key="load")
    st.segmented_control("Visitor type", sorted(X_test.VisitorType.unique()), key="VisitorType", required=True)
    a, b, c = st.columns(3, vertical_alignment="bottom")
    a.selectbox("Month", MONTHS, key="Month")
    b.slider("Closeness to a special day", 0.0, 1.0, step=0.05, key="SpecialDay")
    c.toggle("Weekend", key="Weekend")
    for row in np.array_split(list(NUMBERS), 3):
        for col, k in zip(st.columns(3), row):
            col.number_input(NUMBERS[k][0], min_value=type(NUMBERS[k][1])(0), step=NUMBERS[k][1], key=k)
    for col, k in zip(st.columns(4), CODE_COLUMNS):
        col.selectbox(k, sorted(X_test[k].unique(), key=lambda v: int(v[1:])), key=k)

session = pd.DataFrame([{k: st.session_state[k] for k in RAW_FEATURES}]).astype(X_test[RAW_FEATURES].dtypes.to_dict())
# One predict call: this session as entered, plus the same session at a range of page values
values = np.linspace(0, X_test.PageValues.quantile(0.99), 40)
what_if = pd.concat([session, session.loc[[0] * len(values)].assign(PageValues=values)], ignore_index=True)
what_if = add_derived_features(what_if)[FEATURES]
probs = model.predict_proba(what_if)[:, 1]
p = probs[0]

with result, st.container(border=True):
    st.metric("Purchase probability", f"{p:.0%}")
    if p >= threshold:
        st.success(f"{p:.0%} is at or above your {threshold:.0%} cut-off.", title="Likely buyer")
    else:
        st.warning(f"{p:.0%} is below your {threshold:.0%} cut-off.", title="Likely no purchase")
    st.caption(f"The real session loaded above {'bought' if y_test.iloc[st.session_state.idx] else 'did not buy'}.")
    st.subheader("What if the page value were different?")
    st.line_chart(pd.DataFrame({"Page value": values, "Purchase probability": probs[1:]}), x="Page value",
                  y="Purchase probability", alt="Purchase probability of this session across page values")
    st.caption("Learned from past sessions, so it shows an association, not proof that raising page value causes a sale.")
