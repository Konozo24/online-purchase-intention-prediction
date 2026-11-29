"""Feature set and the preprocessing pipeline.

Every feature is a summary of the whole session, so predictions are made when the session ends
(e.g. to choose who gets a retargeting ad), not while the visitor is still browsing.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from src import config
from src.data import load_sessions

# Not used: OperatingSystems, Browser, Region and TrafficType are anonymous codes whose purchase rates all sit near
# the overall rate (notebooks/eda.ipynb, section 6). One-hot encoded they add ~45 noise columns.
RAW_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Weekend",
    "Month",
    "VisitorType",
]
# Engineered: combinations of several columns of the same session
DERIVED = [
    "total_pages",
    "total_duration",
    "avg_time_per_product_page",
    "product_page_ratio",
    "exit_bounce_gap",
    "engagement_score",
]
FEATURES = RAW_FEATURES + DERIVED


def add_derived_features(df):
    """Features computed from other columns of the same session. app.py calls this again after the user edits one.
    The +1s avoid dividing by zero for sessions with no pages."""
    pages = df.Administrative + df.Informational + df.ProductRelated
    return df.assign(
        total_pages=pages,
        total_duration=df.Administrative_Duration + df.Informational_Duration + df.ProductRelated_Duration,
        avg_time_per_product_page=df.ProductRelated_Duration / (df.ProductRelated + 1),
        product_page_ratio=df.ProductRelated / (pages + 1),
        exit_bounce_gap=df.ExitRates - df.BounceRates,  # large = explored several pages before leaving
        engagement_score=df.ProductRelated * df.ProductRelated_Duration / (df.BounceRates + 1),
    )


def build_from_raw():
    """(X, y) built from the raw sessions file: sample plus engineered features."""
    df = load_sessions()
    return add_derived_features(df)[FEATURES], df[config.TARGET]


def save_features(X, y):
    config.FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    X.assign(**{config.TARGET: y}).to_csv(config.FEATURES_CSV, index=False)


def build_features():
    """(X, y) for the sampled sessions, read from FEATURES_CSV so every member trains on the same file.

    The CSV is created from the raw data the first time. shortcut: a changed feature formula is not detected,
    only added / removed / renamed columns; after editing features, run `python -m src.features` to rebuild it.
    """
    if config.FEATURES_CSV.exists():
        df = pd.read_csv(config.FEATURES_CSV)
        if list(df.columns) == FEATURES + [config.TARGET]:
            return df[FEATURES], df[config.TARGET]
    X, y = build_from_raw()
    save_features(X, y)
    return X, y


def make_preprocessor(scaler):
    """Impute and encode the features; each model file picks `scaler` for the numeric columns.

    Distance- and gradient-based models (kNN, SVM, MLP) need comparable scales, e.g. StandardScaler(); trees split
    one feature at a time, so they pass None. Imputation and one-hot encoding are the same for every model.
    """
    num = make_pipeline(SimpleImputer(strategy="median"), *([scaler] if scaler else []))
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False),
    )
    return ColumnTransformer(
        [
            ("num", num, make_column_selector(dtype_include="number")),
            ("cat", cat, make_column_selector(dtype_exclude="number")),
        ]
    )


if __name__ == "__main__":
    X, y = build_from_raw()  # always rebuild from the raw file, so edited feature code is picked up
    save_features(X, y)
    print(f"wrote {config.FEATURES_CSV}: {X.shape[0]} rows, {X.shape[1]} features + {config.TARGET}")
