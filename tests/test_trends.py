"""
Tests for the trend helpers in src/analysis.py.

Run with:  python -m pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis import monthly_summary, year_over_year  # noqa: E402


def make_lines():
    """Two years of lines with a deliberate gap (no orders in March 2020)."""
    rng = np.random.default_rng(0)

    dates = pd.to_datetime(
        ["2020-01-05", "2020-01-20", "2020-02-10", "2020-04-02", "2020-04-15",
         "2021-01-08", "2021-02-12", "2021-02-25", "2021-03-03", "2021-04-30"]
    )

    rows = []

    for number, date in enumerate(dates):
        for line in range(2):
            sales = float(np.exp(rng.normal(4, 0.5)))
            rows.append(
                {
                    "order_id": f"O{number}",
                    "order_date": date,
                    "customer_id": f"C{number % 3}",
                    "sales": sales,
                    "discount": 0.1 * line,
                    "profit": sales * float(rng.normal(0.1, 0.3))
                }
            )

    return pd.DataFrame(rows)


def test_totals_match_the_data():
    df = make_lines()
    monthly = monthly_summary(df)

    assert np.isclose(monthly["sales"].sum(), df["sales"].sum())
    assert np.isclose(monthly["profit"].sum(), df["profit"].sum())
    assert monthly["orders"].sum() == df["order_id"].nunique()
    assert monthly["order_lines"].sum() == len(df)


def test_margin_is_a_ratio_of_sums_not_an_average():
    df = make_lines()
    monthly = monthly_summary(df)

    january = df[(df["order_date"].dt.year == 2020) & (df["order_date"].dt.month == 1)]
    expected = january["profit"].sum() / january["sales"].sum() * 100

    assert np.isclose(monthly.loc["2020-01-01", "profit_margin_pct"], expected)


def test_missing_months_are_filled():
    df = make_lines()
    monthly = monthly_summary(df)

    assert len(monthly) == 16                      # Jan 2020 to Apr 2021
    assert monthly.loc["2020-03-01", "orders"] == 0
    assert monthly.loc["2020-03-01", "sales"] == 0
    assert np.isnan(monthly.loc["2020-03-01", "profit_margin_pct"])


def test_year_over_year_compares_with_the_same_month():
    df = make_lines()
    monthly = monthly_summary(df)
    yoy = year_over_year(monthly, columns=("sales", "profit_margin_pct"))

    expected = (monthly.loc["2021-02-01", "sales"] / monthly.loc["2020-02-01", "sales"] - 1) * 100
    assert np.isclose(yoy.loc["2021-02-01", "sales_yoy_pct"], expected)

    expected_pp = monthly.loc["2021-02-01", "profit_margin_pct"] - monthly.loc["2020-02-01", "profit_margin_pct"]
    assert np.isclose(yoy.loc["2021-02-01", "profit_margin_pct_yoy_pp"], expected_pp)

    # No prior year for the first twelve months
    assert yoy.iloc[:12].isna().all().all()


def test_zero_prior_month_gives_nan_not_infinity():
    df = make_lines()
    monthly = monthly_summary(df)
    yoy = year_over_year(monthly, columns=("sales",))

    # March 2021 compares with March 2020, which had no orders
    assert np.isnan(yoy.loc["2021-03-01", "sales_yoy_pct"])
    assert not np.isinf(yoy["sales_yoy_pct"].dropna()).any()
