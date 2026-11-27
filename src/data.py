"""Read the simulated Online Shoppers Purchasing Intention sessions from data/raw and split them.

No model features live here (see features.py).
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


def load_sessions():
    """A random sample of SAMPLE_ROWS sessions (one row each), with the target as 0/1."""
    df = pd.read_csv(config.RAW_CSV).drop_duplicates()
    df = df.sample(config.SAMPLE_ROWS, random_state=config.SEED).reset_index(drop=True)
    return df.assign(**{config.TARGET: df[config.TARGET].astype(int), "Weekend": df.Weekend.astype(int)})


def split(X, y):
    """Random split stratified on the target, so train and test keep the same ~15% buyer rate."""
    return train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.SEED)
