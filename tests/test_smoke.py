import numpy as np
import pandas as pd

from src.data import DELIVERED, PURCHASED, split
from src.features import build_features, haversine_km, prior_totals
from src.train import run


def test_all_models_fit_and_score():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({k: rng.normal(size=n) for k in "abcdefgh"})  # >=10 features after encoding
    X["cat"] = rng.choice(["x", "y", "z"], n)
    y = pd.Series((X.a + rng.normal(scale=0.5, size=n) > 0).astype(int))
    res = run(X[:240], X[240:], y[:240], y[240:])
    assert len(res) == 13 and res.auc.notna().all()  # no quality bar: early-stopped MLP is noise on 240 rows


def test_split_is_chronological():
    X, y = build_features()
    assert len(X) == len(y) and set(y) == {0, 1} and "order_purchase_timestamp" not in X
    X_tr, X_te, _, _ = split(X, y)
    assert X_tr.index.max() < X_te.index.min()


def test_history_only_counts_orders_delivered_before_purchase():
    ts = pd.to_datetime
    orders = pd.DataFrame({
        PURCHASED: ts(["2017-01-01", "2017-01-02", "2017-01-10"]),
        DELIVERED: ts(["2017-01-09", "2017-01-05", "2017-01-20"]),
        "seller_id": ["s1", "s1", "s1"], "late": [1, 0, 0], "delivery_days": [8.0, 3.0, 10.0]})
    totals = prior_totals(orders, "seller_id")
    # Order 2 was bought before order 1 arrived, so it must not see order 1's outcome
    assert totals.n.tolist() == [0, 0, 2]
    assert totals.n_late.tolist() == [0, 0, 1]


def test_haversine_sao_paulo_to_rio_is_about_360_km():
    assert 340 < haversine_km(-23.55, -46.63, -22.91, -43.17) < 380


def test_features_are_complete_and_in_range():
    X, _ = build_features()
    assert X.seller_late_rate.between(0, 1).all() and X.recent_late_rate.between(0, 1).all()
    assert X.distance_km.notna().mean() > 0.99
    assert X.category.notna().all()


def test_customer_state_is_not_a_model_feature():
    X, _ = build_features(extra_columns=["customer_state"])
    assert "customer_state" in X and "customer_state" not in build_features()[0]
