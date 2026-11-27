"""Read the DataCo supply-chain table from data/raw, clean it into one row per shipped order, and split by time.

No model features live here (see features.py); the delivery date stays in the table because
the target and the history features are built from it.
"""
from pathlib import Path

import pandas as pd

from src import config

PURCHASED = "order_date"
DELIVERED = "delivered_date"
RAW_CSV = "DataCoSupplyChainDataset.csv"


def load_orders(path=config.DATA_DIR):
    """One row per shipped order, sorted by order time, with the target and the basic time columns."""
    raw = pd.read_csv(Path(path) / RAW_CSV, encoding="latin-1")
    raw.columns = raw.columns.str.strip()  # several DataCo headers carry trailing spaces
    raw = raw[raw["Delivery Status"] != "Shipping canceled"]  # never shipped, so on time / late is undefined
    raw[PURCHASED] = pd.to_datetime(raw["order date (DateOrders)"], format="%m/%d/%Y %H:%M")

    # DataCo has one row per order item; every item of an order shares its customer, shipping and outcome
    df = raw.groupby("Order Id").agg(
        **{PURCHASED: (PURCHASED, "first")},
        customer_id=("Order Customer Id", "first"),
        late=("Late_delivery_risk", "first"),
        delivery_days=("Days for shipping (real)", "first"),
        promised_days=("Days for shipment (scheduled)", "first"),
        shipping_mode=("Shipping Mode", "first"), payment_type=("Type", "first"),
        market=("Market", "first"), region=("Order Region", "first"), segment=("Customer Segment", "first"),
        category=("Category Name", "first"), department=("Department Name", "first"),
        product=("Product Name", "first"),
        n_items=("Order Item Id", "count"), quantity=("Order Item Quantity", "sum"),
        sales=("Sales", "sum"), discount_rate=("Order Item Discount Rate", "mean"),
    ).sort_values(PURCHASED, kind="stable").reset_index(drop=True)

    when = df[PURCHASED]
    return df.assign(
        **{DELIVERED: when + pd.to_timedelta(df.delivery_days, unit="D")},
        order_hour=when.dt.hour, order_dow=when.dt.dayofweek, order_month=when.dt.month)


def split(X, y):
    """Train on the earliest orders, test on the latest (an order has one timestamp, so none is split)."""
    n = int(len(X) * (1 - config.TEST_SIZE))
    return X[:n], X[n:], y[:n], y[n:]
