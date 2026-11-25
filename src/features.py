"""Feature engineering and the preprocessing pipeline.

Every feature is something known at checkout. Delivery dates are only used to
build the history features, and a history feature only counts orders that were
delivered *before* the order being scored was placed.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config
from src.data import DELIVERED, PURCHASED, load_orders, load_zip_coords

SELLER_PRIOR_WEIGHT = 20  # a seller needs ~20 past orders before their own late rate outweighs the platform's
RECENT_WINDOW = "14D"  # how far back the platform-wide recent late rate looks
CYCLICAL_PERIODS = {"order_hour": 24, "order_dow": 7, "order_month": 12}

FEATURES = [
    # customer_state is left out on purpose: route and distance features generalise better (see ablation)
    "seller_state", "same_state", "category", "payment_type", "installments",
    "n_items", "n_sellers", "price", "freight", "freight_ratio", "weight_g", "volume_cm3",
    "promised_days", "distance_km", "route_mean_days", "route_slack_days",
    "seller_n_prior", "seller_late_rate", "recent_late_rate",
    "order_hour", "order_dow", "order_month",
]


def haversine_km(lat1, lng1, lat2, lng2):
    """Great-circle distance between two points on Earth, in km."""
    lat1, lng1, lat2, lng2 = map(np.radians, (lat1, lng1, lat2, lng2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def add_distance(df, coords):
    """Seller-to-customer distance, using the average coordinates of each zip-code prefix."""
    seller = coords.reindex(df.seller_zip).to_numpy()
    customer = coords.reindex(df.customer_zip).to_numpy()
    return df.assign(distance_km=haversine_km(seller[:, 0], seller[:, 1], customer[:, 0], customer[:, 1]))


def prior_totals(df, key):
    """For each order: how many earlier orders with the same `key` were delivered before it was
    purchased, how many of those were late, and their total delivery days.

    `df` must be sorted by purchase time. Orders delivered at or after the purchase moment are
    not counted, because their outcome was not known yet.
    """
    deliveries = df[[DELIVERED, key, "late", "delivery_days"]].sort_values(DELIVERED)
    group = deliveries.groupby(key)
    deliveries = deliveries.assign(
        n=group.cumcount() + 1, n_late=group.late.cumsum(), days_sum=group.delivery_days.cumsum())
    totals = pd.merge_asof(df[[PURCHASED, key]], deliveries[[DELIVERED, key, "n", "n_late", "days_sum"]],
                           left_on=PURCHASED, right_on=DELIVERED, by=key, allow_exact_matches=False)
    return totals[["n", "n_late", "days_sum"]].fillna(0)


def recent_late_rate(df):
    """Platform-wide late rate among orders delivered in the RECENT_WINDOW before each purchase."""
    deliveries = df[[DELIVERED, "late"]].sort_values(DELIVERED)
    rolling = deliveries.set_index(DELIVERED).late.rolling(RECENT_WINDOW).mean()
    deliveries = deliveries.assign(rate=rolling.to_numpy())
    return pd.merge_asof(df[[PURCHASED]], deliveries[[DELIVERED, "rate"]], left_on=PURCHASED,
                         right_on=DELIVERED, allow_exact_matches=False)["rate"].to_numpy()


def add_history_features(df):
    """Seller track record, route speed and recent platform lateness, all as known at purchase time."""
    recent = recent_late_rate(df)
    seller = prior_totals(df, "seller_id")
    route = prior_totals(df.assign(route=df.seller_state + ">" + df.customer_state), "route")
    return df.assign(
        recent_late_rate=recent,
        seller_n_prior=seller.n.to_numpy(),
        # Shrink towards the platform rate so a seller with 1 past order is not 0% or 100% late
        seller_late_rate=((seller.n_late + SELLER_PRIOR_WEIGHT * recent) / (seller.n + SELLER_PRIOR_WEIGHT)).to_numpy(),
        route_mean_days=(route.days_sum / route.n.replace(0, np.nan)).to_numpy())


def add_derived_features(df):
    """Features computed from other columns. app.py calls this again after the user edits an order."""
    return df.assign(
        same_state=(df.customer_state == df.seller_state).astype(int),
        freight_ratio=df.freight / df.price.replace(0, np.nan),
        route_slack_days=df.promised_days - df.route_mean_days)


def build_features(path=config.DATA_DIR, extra_columns=()):
    """(X, y) for every delivered order since config.START_DATE, sorted by purchase time.

    `extra_columns` adds non-feature columns (e.g. for the app's form); fitted models ignore them.
    """
    df = add_derived_features(add_history_features(add_distance(load_orders(path), load_zip_coords(path))))
    # History is built from all orders first, so early 2017 orders still see the 2016 deliveries
    df = df[df[PURCHASED] >= config.START_DATE].reset_index(drop=True)
    return df[FEATURES + list(extra_columns)], df[config.TARGET]


def _cyclical_columns(X):
    return [c for c in CYCLICAL_PERIODS if c in X.columns]


def _plain_numeric_columns(X):
    return [c for c in X.select_dtypes("number").columns if c not in CYCLICAL_PERIODS]


def encode_cyclical(X):
    """Map hour / weekday / month onto a circle, so 23:00 sits next to 00:00 and December next to January."""
    angle = 2 * np.pi * X / pd.Series(CYCLICAL_PERIODS)[X.columns]
    return np.hstack([np.sin(angle), np.cos(angle)])


def make_preprocessor():
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False),
        OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False),
    )
    return ColumnTransformer([("num", num, _plain_numeric_columns),
                              ("cyc", FunctionTransformer(encode_cyclical), _cyclical_columns),
                              ("cat", cat, make_column_selector(dtype_exclude="number"))])


if __name__ == "__main__":
    X, y = build_features()
    config.FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    X.assign(**{config.TARGET: y}).to_csv(config.FEATURES_CSV, index=False)
    print(f"wrote {config.FEATURES_CSV}: {X.shape[0]} rows, {X.shape[1]} features + {config.TARGET}")
