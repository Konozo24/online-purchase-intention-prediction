"""Read the Online Shoppers Purchasing Intention sessions from data/raw and split them.

No model features live here (see features.py).
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_sessions():
    """A random sample of SAMPLE_ROWS sessions (one row each), with the target as 0/1."""
    if not config.RAW_CSV.exists():
        raise FileNotFoundError(f"Raw data not found at {config.RAW_CSV}. Download it into data/raw first.")
    df = pd.read_csv(config.RAW_CSV).drop_duplicates()
    missing = {config.TARGET, "Weekend"} - set(df.columns)
    if missing:
        raise ValueError(f"{config.RAW_CSV} is missing the columns {sorted(missing)}; is it the right file?")
    df = df.sample(config.SAMPLE_ROWS, random_state=config.SEED).reset_index(drop=True)
    return df.assign(**{config.TARGET: df[config.TARGET].astype(int), "Weekend": df.Weekend.astype(int)})


def split(X, y):
    """Random split stratified on the target, so train and test keep the same ~15% buyer rate."""
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)


def stratified_sample(X, y, n):
    """At most n rows with the same buyer rate as (X, y); all rows if there are fewer. Same seed every call."""
    if len(X) <= n:
        return X, y
    X, _, y, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=config.SEED)
    return X, y
