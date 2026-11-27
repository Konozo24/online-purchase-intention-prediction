"""Late-delivery risk prototype. Run `python -m src.train m1` once, then `streamlit run app.py`."""
import random

import joblib
import pandas as pd
import streamlit as st

from src import config
from src.data import split
from src.features import add_derived_features, build_features

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# Track records keyed by shipping mode and/or region: looked up again when the user edits either one
ROUTE_COLS = ["route_n_prior", "route_late_rate", "route_mean_days", "mode_late_rate", "region_late_rate"]

st.set_page_config(page_title="Late delivery risk", page_icon=":material/local_shipping:", layout="wide")


@st.cache_data(show_spinner="Loading orders...")
def load_orders():
    X, y = build_features(extra_columns=["promised_days"])  # not a model feature, but the form shows it per mode
    _, X_test, _, y_test = split(X, y)
    X_test, y_test = X_test.reset_index(drop=True), y_test.reset_index(drop=True)
    # Latest known track record of each shipping mode + region, so editing either one moves the route features too
    routes = X_test.groupby(["shipping_mode", "region"])[ROUTE_COLS].last()
    return X_test, y_test, routes


@st.cache_resource(show_spinner="Loading model...")
def load_model(name):
    return joblib.load(config.SAVED_DIR / f"{name}.joblib")


def load_random_order():
    st.session_state.idx = random.randrange(len(X_test))
    o = X_test.iloc[st.session_state.idx]
    st.session_state.update(
        mode=o.shipping_mode, pay=o.payment_type, segment=o.segment, region=o.region, category=o.category,
        sales=float(o.sales), quantity=int(o.quantity), items=int(o.n_items), discount=float(o.discount_rate),
        hour=int(o.order_hour), dow=int(o.order_dow), month=int(o.order_month))


def with_route(df):
    """Swap in the route track record for each row's shipping mode + region; unseen pairs keep their own."""
    found = routes.reindex(pd.MultiIndex.from_frame(df[["shipping_mode", "region"]])).set_axis(df.index)
    return df.assign(**found.combine_first(df[ROUTE_COLS]))


X_test, y_test, routes = load_orders()
# DataCo fixes the scheduled days per shipping mode, the market per region and the department per category
promised = X_test.groupby("shipping_mode").promised_days.agg(lambda s: s.mode()[0])
market_of = X_test.groupby("region").market.first()
department_of = X_test.groupby("category").department.first()

saved = sorted(p.stem for p in config.SAVED_DIR.glob("*.joblib"))
if not saved:
    st.error("No trained model found. Run `python -m src.train m1` first.")
    st.stop()
if "idx" not in st.session_state:
    load_random_order()

with st.sidebar:
    name = st.selectbox("Model", saved, index=saved.index("m1_base") if "m1_base" in saved else 0)
    model = load_model(name)
    # Start at the cost-tuned threshold from train.py; older saved models without one fall back to 0.5
    tuned = getattr(model, "best_threshold_", 0.5)
    threshold = st.slider("Flag orders at or above", 0.01, 0.99, round(float(tuned), 2), 0.01, key=f"threshold_{name}")

st.title("Will this order arrive late?")
st.caption("DataCo supply chain: score an order at checkout, using only what is known when it is placed.")

form, result = st.columns([3, 2])

with form, st.container(border=True):
    st.button("Load a random real order", on_click=load_random_order, icon=":material/shuffle:", key="load")
    mode = st.segmented_control("Shipping mode", list(promised.index), key="mode", required=True,
                                format_func=lambda m: f"{m} ({promised[m]} d)")
    pay = st.segmented_control("Payment type", sorted(X_test.payment_type.unique()), key="pay", required=True)
    segment = st.segmented_control("Customer segment", sorted(X_test.segment.unique()), key="segment", required=True)
    a, b = st.columns(2)
    region = a.selectbox("Destination region", sorted(market_of.index), key="region")
    category = b.selectbox("Product category", sorted(department_of.index), key="category")
    a, b, c, d = st.columns(4)
    sales = a.number_input("Order value", min_value=0.0, step=10.0, key="sales")
    quantity = b.number_input("Units", min_value=1, max_value=50, key="quantity")
    items = c.number_input("Order lines", min_value=1, max_value=10, key="items")
    discount = d.number_input("Avg discount", min_value=0.0, max_value=0.5, step=0.01, key="discount")
    a, b, c = st.columns(3)
    hour = a.slider("Order hour", 0, 23, key="hour")
    dow = b.selectbox("Order day", range(7), format_func=DAYS.__getitem__, key="dow")
    month = c.selectbox("Order month", range(1, 13), key="month")

# Start from the loaded real order so the columns the form does not ask for (customer history) stay realistic
order = X_test.iloc[[st.session_state.idx]].assign(
    payment_type=pay, segment=segment, region=region, market=market_of[region],
    category=category, department=department_of[category], sales=sales, quantity=quantity, n_items=items,
    discount_rate=discount, order_hour=hour, order_dow=dow, order_month=month)
# One predict call scores the chosen shipping mode and every alternative
what_if = add_derived_features(with_route(pd.concat(
    [order.assign(shipping_mode=m, promised_days=promised[m]) for m in promised.index], ignore_index=True)))
risk = pd.Series(model.predict_proba(what_if)[:, 1], index=promised.index, name="Late risk")
p = risk[mode]

with result, st.container(border=True):
    st.metric("Late risk", f"{p:.0%}")
    if p >= threshold:
        st.error(f"{p:.0%} is at or above your {threshold:.0%} cut-off.", title="Likely late")
    else:
        st.success(f"{p:.0%} is below your {threshold:.0%} cut-off.", title="Likely on time")
    st.caption(f"The real order loaded above was {'late' if y_test.iloc[st.session_state.idx] else 'on time'}.")
    st.subheader("What if we shipped it another way?")
    st.bar_chart(risk, x_label="Shipping mode", y_label="Late risk", alt="Late risk of this order for each shipping mode")
    st.caption("Learned from past orders, so it shows an association, not proof that switching mode prevents lateness.")
