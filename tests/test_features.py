"""
Leakage tests for src/features.py.

Run with:  python -m pytest tests/
The tests build their own small dataset, so they need no data files.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas.testing as pdt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import (  # noqa: E402
    HISTORY_FEATURES_NO_PROFIT,
    HISTORY_FEATURES_PROFIT,
    add_history_features
)

ALL_FEATURES = HISTORY_FEATURES_NO_PROFIT + HISTORY_FEATURES_PROFIT


def make_lines(seed=0, n_orders=120):
    """Small synthetic order lines: 2 to 3 lines per order, 2 years of dates."""
    rng = np.random.default_rng(seed)

    order_dates = pd.to_datetime("2020-01-01") + pd.to_timedelta(
        rng.integers(0, 730, n_orders), unit="D"
    )
    order_customers = rng.integers(1, 25, n_orders)

    rows = []

    for number in range(n_orders):
        for _ in range(rng.integers(2, 4)):
            sales = float(np.exp(rng.normal(4, 1)))
            rows.append(
                {
                    "order_id": f"O{number}",
                    "order_date": order_dates[number],
                    "customer_id": f"C{order_customers[number]}",
                    "product_id": f"P{rng.integers(1, 15)}",
                    "sales": sales,
                    "discount": float(rng.choice([0, 0.1, 0.2, 0.4])),
                    "profit": sales * float(rng.normal(0.1, 0.3))
                }
            )

    return pd.DataFrame(rows)


def naive_features(df, row):
    """Recompute every feature for one line by filtering the whole table."""
    earlier = df[df["order_date"] < row["order_date"]]

    product = earlier[earlier["product_id"] == row["product_id"]]
    customer = earlier[earlier["customer_id"] == row["customer_id"]]

    def ratio(numerator, denominator):
        return numerator / denominator if denominator > 0 else np.nan

    return {
        "prior_product_lines": float(len(product)),
        "prior_product_avg_discount": ratio(product["discount"].sum(), len(product)),
        "prior_product_margin": ratio(product["profit"].sum(), product["sales"].sum()),
        "prior_product_loss_share": ratio((product["profit"] < 0).sum(), len(product)),
        "prior_customer_orders": float(customer["order_id"].nunique()),
        "prior_customer_sales": float(customer["sales"].sum()),
        "prior_customer_avg_discount": ratio(customer["discount"].sum(), len(customer)),
        "prior_customer_margin": ratio(customer["profit"].sum(), customer["sales"].sum()),
        "days_since_last_order": (
            float((row["order_date"] - customer["order_date"].max()).days)
            if len(customer) else np.nan
        )
    }


def test_rows_and_index_are_preserved():
    df = make_lines()
    df.index = df.index + 1000

    out = add_history_features(df)

    assert len(out) == len(df)
    assert (out.index == df.index).all()
    assert (out["sales"].to_numpy() == df["sales"].to_numpy()).all()


def test_matches_naive_calculation():
    df = make_lines()
    out = add_history_features(df)

    for position in np.random.default_rng(1).choice(len(df), size=80, replace=False):
        expected = naive_features(df, df.iloc[position])

        for name, value in expected.items():
            actual = out.iloc[position][name]

            if np.isnan(value):
                assert np.isnan(actual), f"{name} at row {position}: expected NaN, got {actual}"
            else:
                assert np.isclose(actual, value), f"{name} at row {position}: {actual} != {value}"


def test_future_rows_do_not_change_earlier_features():
    """Altering anything on or after a date must not move features dated on or before it."""
    df = make_lines()
    cutoff = pd.Timestamp("2020-12-31")

    altered = df.copy()
    late = altered["order_date"] >= cutoff

    altered.loc[late, "profit"] = altered.loc[late, "profit"] * 100 + 5000
    altered.loc[late, "sales"] = altered.loc[late, "sales"] * 7
    altered.loc[late, "discount"] = 0.8

    original_features = add_history_features(df)
    altered_features = add_history_features(altered)

    unaffected = df["order_date"] <= cutoff

    pdt.assert_frame_equal(
        original_features.loc[unaffected, ALL_FEATURES],
        altered_features.loc[unaffected, ALL_FEATURES]
    )


def test_same_day_orders_do_not_see_each_other():
    df = pd.DataFrame(
        {
            "order_id": ["A", "B"],
            "order_date": pd.to_datetime(["2021-05-01", "2021-05-01"]),
            "customer_id": ["C1", "C1"],
            "product_id": ["P1", "P1"],
            "sales": [100.0, 200.0],
            "discount": [0.0, 0.2],
            "profit": [-30.0, 40.0]
        }
    )

    out = add_history_features(df)

    assert (out["prior_customer_orders"] == 0).all()
    assert (out["prior_product_lines"] == 0).all()
    assert out["prior_product_margin"].isna().all()
    assert out["days_since_last_order"].isna().all()


def test_first_time_customer_has_no_history():
    df = make_lines()
    out = add_history_features(df)

    first_dates = df.groupby("customer_id")["order_date"].transform("min")
    first_visit = df["order_date"] == first_dates

    assert (out.loc[first_visit, "prior_customer_orders"] == 0).all()
    assert out.loc[first_visit, "days_since_last_order"].isna().all()
    assert out.loc[first_visit, "prior_customer_margin"].isna().all()
