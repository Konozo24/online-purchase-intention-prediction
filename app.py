"""Late-delivery risk prototype. Run `python -m src.train m1` once, then `streamlit run app.py`."""
import random

import joblib
import pandas as pd
import streamlit as st

from src import config
from src.data import split
from src.features import add_derived_features, build_features

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.set_page_config(page_title="Late delivery risk", page_icon=":material/local_shipping:", layout="wide")


@st.cache_data(show_spinner="Loading orders...")
def load_orders():
    X, y = build_features(extra_columns=["customer_state"])  # form input only; the model uses same_state
    _, X_test, _, y_test = split(X, y)
    return X_test.reset_index(drop=True), y_test.reset_index(drop=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model(name):
    return joblib.load(config.SAVED_DIR / f"{name}.joblib")


def load_random_order():
    st.session_state.idx = random.randrange(len(X_test))
    o = X_test.iloc[st.session_state.idx]
    st.session_state.update(
        pay=o.payment_type, cust=o.customer_state, seller=o.seller_state, category=o.category,
        price=float(o.price), freight=float(o.freight), items=int(o.n_items), days=int(o.promised_days),
        hour=int(o.order_hour), dow=int(o.order_dow), month=int(o.order_month))


X_test, y_test = load_orders()
saved = sorted(p.stem for p in config.SAVED_DIR.glob("*.joblib"))
if not saved:
    st.error("No trained model found. Run `python -m src.train m1` first.")
    st.stop()
if "idx" not in st.session_state:
    load_random_order()

with st.sidebar:
    name = st.selectbox("Model", saved, index=saved.index("m1_tuned") if "m1_tuned" in saved else 0)
    model = load_model(name)
    # Start at the cost-tuned threshold from train.py; older saved models without one fall back to 0.5
    tuned = getattr(model, "best_threshold_", 0.5)
    threshold = st.slider("Flag orders at or above", 0.01, 0.99, round(float(tuned), 2), 0.01, key=f"threshold_{name}")

st.title("Will this order arrive late?")
st.caption("Olist marketplace: score an order at checkout, using only what is known when it is placed.")

form, result = st.columns([3, 2])

with form, st.container(border=True):
    st.button("Load a random real order", on_click=load_random_order, icon=":material/shuffle:", key="load")
    pay = st.segmented_control("Payment type", sorted(X_test.payment_type.unique()), key="pay", required=True)
    a, b = st.columns(2)
    cust = a.selectbox("Customer state", sorted(X_test.customer_state.unique()), key="cust")
    seller = b.selectbox("Seller state", sorted(X_test.seller_state.unique()), key="seller")
    category = st.selectbox("Product category", sorted(X_test.category.unique()), key="category")
    a, b, c = st.columns(3)
    price = a.number_input("Items price", min_value=0.0, step=10.0, key="price")
    freight = b.number_input("Freight", min_value=0.0, step=1.0, key="freight")
    items = c.slider("Items", 1, 10, key="items")
    days = st.slider("Promised delivery (days)", 1, 60, key="days")
    a, b, c = st.columns(3)
    hour = a.slider("Order hour", 0, 23, key="hour")
    dow = b.selectbox("Order day", range(7), format_func=DAYS.__getitem__, key="dow")
    month = c.selectbox("Order month", range(1, 13), key="month")

# Start from the loaded real order so the columns the form does not ask for (weight, seller history) stay realistic.
# shortcut: distance_km and route_mean_days keep the loaded order's route; look them up per state pair if
# users start editing the states a lot
order = X_test.iloc[[st.session_state.idx]].assign(
    payment_type=pay, customer_state=cust, seller_state=seller,
    category=category, price=price, freight=freight, n_items=items,
    promised_days=days, order_hour=hour, order_dow=dow, order_month=month)
# One predict call scores the chosen promise and every alternative
grid = sorted({*range(5, 61, 5), days})
what_if = add_derived_features(pd.concat([order.assign(promised_days=d) for d in grid]))  # refresh slack per row
risk = pd.Series(model.predict_proba(what_if)[:, 1], index=grid)
p = risk[days]

with result, st.container(border=True):
    st.metric("Late risk", f"{p:.0%}")
    if p >= threshold:
        st.error(f"{p:.0%} is at or above your {threshold:.0%} cut-off.", title="Likely late")
    else:
        st.success(f"{p:.0%} is below your {threshold:.0%} cut-off.", title="Likely on time")
    st.caption(f"The real order loaded above was {'late' if y_test.iloc[st.session_state.idx] else 'on time'}.")
    st.subheader("What if we promised a different delivery time?")
    st.line_chart(risk, x_label="Promised days", y_label="Late risk")
    st.caption("Learned from past orders, so it shows an association, not proof that a longer promise prevents lateness.")
