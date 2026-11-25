"""Read the Olist tables from data/raw, clean them into one row per delivered order, and split by time.

No model features live here (see features.py); delivery dates stay in the table because
the target and the history features are built from them.
"""
from pathlib import Path

import pandas as pd

from src import config

PURCHASED = "order_purchase_timestamp"
DELIVERED = "order_delivered_customer_date"
PROMISED = "order_estimated_delivery_date"


def _read(path, name, **kwargs):
    return pd.read_csv(Path(path) / f"olist_{name}_dataset.csv", **kwargs)


def _items_per_order(path):
    """Collapse item rows to one row per order. Orders with several sellers keep the first seller."""
    items = (_read(path, "order_items")
             .merge(_read(path, "products"), on="product_id", how="left")
             .merge(_read(path, "sellers"), on="seller_id", how="left"))
    items["volume_cm3"] = items.product_length_cm * items.product_height_cm * items.product_width_cm
    by_order = items.groupby("order_id")
    summary = by_order.agg(
        n_items=("order_item_id", "count"), n_sellers=("seller_id", "nunique"),
        price=("price", "sum"), freight=("freight_value", "sum"),
        category=("product_category_name", "first"), seller_id=("seller_id", "first"),
        seller_state=("seller_state", "first"), seller_zip=("seller_zip_code_prefix", "first"))
    # min_count=1 keeps "no dimensions recorded" as NaN for the imputer, instead of a fake 0
    size = by_order[["product_weight_g", "volume_cm3"]].sum(min_count=1).rename(
        columns={"product_weight_g": "weight_g"})
    return summary.join(size)


def _payments_per_order(path):
    return _read(path, "order_payments").groupby("order_id").agg(
        payment_type=("payment_type", "first"), installments=("payment_installments", "max"))


def load_zip_coords(path=config.DATA_DIR):
    """Average (lat, lng) of each zip-code prefix."""
    return _read(path, "geolocation").groupby("geolocation_zip_code_prefix")[
        ["geolocation_lat", "geolocation_lng"]].mean()


def load_orders(path=config.DATA_DIR):
    """One row per delivered order, sorted by purchase time, with the target and the basic time columns."""
    orders = _read(path, "orders", parse_dates=[PURCHASED, DELIVERED, PROMISED])
    orders = orders[orders.order_status == "delivered"].dropna(subset=[DELIVERED])
    customers = _read(path, "customers")[["customer_id", "customer_state", "customer_zip_code_prefix"]]

    df = (orders.merge(customers.rename(columns={"customer_zip_code_prefix": "customer_zip"}), on="customer_id")
          .merge(_items_per_order(path), on="order_id")
          .merge(_payments_per_order(path), on="order_id")
          .sort_values(PURCHASED, kind="stable").reset_index(drop=True))

    when = df[PURCHASED]
    return df.assign(
        late=(df[DELIVERED] > df[PROMISED]).astype(int),
        delivery_days=(df[DELIVERED] - when).dt.total_seconds() / 86400,
        promised_days=(df[PROMISED] - when).dt.total_seconds() / 86400,
        order_hour=when.dt.hour, order_dow=when.dt.dayofweek, order_month=when.dt.month,
        category=df.category.fillna("unknown"))


def split(X, y):
    """Train on the earliest orders, test on the latest (an order has one timestamp, so none is split)."""
    n = int(len(X) * (1 - config.TEST_SIZE))
    return X[:n], X[n:], y[:n], y[n:]
