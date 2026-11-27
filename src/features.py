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
from src.data import DELIVERED, PURCHASED, load_orders

PRIOR_WEIGHT = 20  # a route or customer needs ~20 past orders before its own late rate outweighs the platform's
RECENT_WINDOW = "14D"  # how far back the platform-wide recent late rate looks
CYCLICAL_PERIODS = {"order_hour": 24, "order_dow": 7, "order_month": 12}

FEATURES = [
    "shipping_mode", "payment_type", "market", "region", "segment", "category", "department",
    # promised_days is not a feature: DataCo fixes it per shipping mode (0/1/2/4 days), so it duplicates shipping_mode.
    # It is still used to compute route_slack_days.
    "n_items", "quantity", "sales", "discount_rate",
    "route_n_prior", "route_late_rate", "route_mean_days", "route_slack_days",
    "customer_n_prior", "customer_late_rate", "recent_late_rate",
    "mode_late_rate", "region_late_rate", "product_late_rate",
    "order_hour", "order_dow", "order_month",
]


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
    """Track record of the shipping route (mode + destination region) and of the customer, plus recent
    platform lateness, all as known at order time."""
    recent = recent_late_rate(df)
    route = prior_totals(df.assign(route=df.shipping_mode + ">" + df.region), "route")
    customer = prior_totals(df, "customer_id")
    # Shrink towards the platform rate so a key with 1 past order is not 0% or 100% late
    shrunk = lambda t: ((t.n_late + PRIOR_WEIGHT * recent) / (t.n + PRIOR_WEIGHT)).to_numpy()
    # Time-ordered target encoding: only outcomes known before the purchase, so no out-of-fold scheme is needed
    rates = {f"{k}_late_rate": shrunk(prior_totals(df, col))
             for k, col in [("mode", "shipping_mode"), ("region", "region"), ("product", "product")]}
    return df.assign(
        **rates,
        recent_late_rate=recent,
        route_n_prior=route.n.to_numpy(), route_late_rate=shrunk(route),
        route_mean_days=(route.days_sum / route.n.replace(0, np.nan)).to_numpy(),
        customer_n_prior=customer.n.to_numpy(), customer_late_rate=shrunk(customer))


def add_derived_features(df):
    """Features computed from other columns. app.py calls this again after the user edits an order."""
    return df.assign(route_slack_days=df.promised_days - df.route_mean_days)


def build_features(path=config.DATA_DIR, extra_columns=()):
    """(X, y) for every shipped order since config.START_DATE, sorted by order time.

    `extra_columns` adds non-feature columns (e.g. for the app's form); fitted models ignore them.
    """
    df = add_derived_features(add_history_features(load_orders(path)))
    # History is built from all orders first, so the first kept orders already see earlier deliveries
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
    )
    return ColumnTransformer([("num", num, _plain_numeric_columns),
                              ("cyc", FunctionTransformer(encode_cyclical), _cyclical_columns),
                              ("cat", cat, make_column_selector(dtype_exclude="number"))])


def model_pipeline(pre, *steps):
    """Preprocess -> `steps`. No resampling: ~57% of DataCo orders are late, so the classes are near balanced."""
    return make_pipeline(pre, *steps)


if __name__ == "__main__":
    X, y = build_features()
    config.FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    X.assign(**{config.TARGET: y}).to_csv(config.FEATURES_CSV, index=False)
    print(f"wrote {config.FEATURES_CSV}: {X.shape[0]} rows, {X.shape[1]} features + {config.TARGET}")
