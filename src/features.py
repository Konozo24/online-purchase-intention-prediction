"""Feature set and the preprocessing pipeline.

Every feature is a summary of the whole session, so predictions are made when the session ends
(e.g. to choose who gets a retargeting ad), not while the visitor is still browsing.
"""
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config
from src.data import load_sessions

# Stored as integers, but they are IDs (browser 2 is not "twice" browser 1), so they are one-hot encoded
CODE_COLUMNS = ["OperatingSystems", "Browser", "Region", "TrafficType"]
RAW_FEATURES = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "Weekend", "Month", "VisitorType", *CODE_COLUMNS,
]
# Combinations of several columns, which a single tree split or EBM curve cannot express on its own
DERIVED = ["total_pages", "total_duration", "avg_time_per_product_page", "product_page_ratio", "exit_bounce_gap",
           "engagement_score"]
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
        engagement_score=df.ProductRelated * df.ProductRelated_Duration / (df.BounceRates + 1))


def build_features(path=config.DATA_DIR):
    """(X, y) for the sampled sessions."""
    df = load_sessions(path)
    df = df.assign(**{c: "c" + df[c].astype(str) for c in CODE_COLUMNS})  # text, so they are treated as categories
    return add_derived_features(df)[FEATURES], df[config.TARGET]


def make_preprocessor():
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False),
    )
    return ColumnTransformer([("num", num, make_column_selector(dtype_include="number")),
                              ("cat", cat, make_column_selector(dtype_exclude="number"))])


def model_pipeline(pre, *steps):
    """Preprocess -> `steps`. No resampling: the cost-tuned threshold handles the ~15% buyer rate instead."""
    return make_pipeline(pre, *steps)


if __name__ == "__main__":
    X, y = build_features()
    config.FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    X.assign(**{config.TARGET: y}).to_csv(config.FEATURES_CSV, index=False)
    print(f"wrote {config.FEATURES_CSV}: {X.shape[0]} rows, {X.shape[1]} features + {config.TARGET}")
