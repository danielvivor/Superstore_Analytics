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


# ----------------------------------------------------------------------
# Seasonality helpers
# ----------------------------------------------------------------------

from analysis import (  # noqa: E402
    seasonal_consistency,
    seasonal_index,
    seasonal_ratios,
    seasonality_test
)


def make_monthly(seasonal_amplitude, seed, years=4, growth=0.10):
    """Monthly table with yearly growth, a known seasonal pattern and noise."""
    rng = np.random.default_rng(seed)

    months = pd.date_range("2018-01-01", periods=12 * years, freq="MS")

    pattern = 1 + seasonal_amplitude * np.cos(2 * np.pi * (months.month - 11) / 12)
    level = (1 + growth) ** (months.year - 2018)
    noise = rng.normal(1, 0.05, len(months))

    return pd.DataFrame({"sales": 1000 * level * pattern * noise}, index=months)


def test_each_year_averages_to_100_after_ratios():
    table = make_monthly(0.3, seed=0)
    ratios = seasonal_ratios(table, "sales")

    assert np.allclose(ratios.mean(axis=1), 100)
    assert ratios.shape == (4, 12)


def test_incomplete_years_are_dropped():
    table = make_monthly(0.3, seed=0).iloc[:-3]       # last year has only 9 months

    assert seasonal_ratios(table, "sales").shape == (3, 12)


def test_seasonal_index_finds_the_planted_peak():
    table = make_monthly(0.3, seed=0)
    index = seasonal_index(table, "sales")

    assert index["index"].idxmax() == 11               # pattern peaks in month 11
    assert index["index"].idxmin() == 5                # and bottoms out six months later


def test_seasonality_test_detects_a_real_pattern_and_not_noise():
    seasonal = seasonality_test(make_monthly(0.3, seed=0), "sales", n_perm=2000)
    flat = seasonality_test(make_monthly(0.0, seed=2), "sales", n_perm=2000)

    assert seasonal["p_value"] < 0.01
    assert seasonal["eta_squared"] > 0.5
    assert flat["p_value"] > 0.05


def test_consistency_is_high_when_the_pattern_repeats():
    consistency = seasonal_consistency(make_monthly(0.3, seed=0), "sales")

    assert (consistency["spearman_with_other_years"] > 0.8).all()


# ----------------------------------------------------------------------
# Decomposition and trend growth
# ----------------------------------------------------------------------

from analysis import decompose_monthly, trend_growth  # noqa: E402


def make_growing(growth, seed, years=4, noise=0.08):
    """Monthly sales with exponential growth, seasonality and noise."""
    rng = np.random.default_rng(seed)

    months = pd.date_range("2018-01-01", periods=12 * years, freq="MS")
    pattern = 1 + 0.3 * np.cos(2 * np.pi * (months.month - 11) / 12)
    level = (1 + growth) ** (np.arange(len(months)) / 12)

    return pd.DataFrame(
        {"sales": 1000 * level * pattern * rng.normal(1, noise, len(months))},
        index=months
    )


def test_multiplicative_decomposition_rebuilds_the_series():
    table = make_growing(0.10, seed=0)
    parts = decompose_monthly(table, "sales").dropna()

    rebuilt = parts["trend"] * parts["seasonal"] * parts["remainder"]

    assert np.allclose(rebuilt, parts["observed"])


def test_seasonal_factors_average_one_and_trend_loses_six_months_each_end():
    table = make_growing(0.10, seed=0)
    parts = decompose_monthly(table, "sales")

    factors = parts.groupby(parts.index.month)["seasonal"].first()

    assert np.isclose(factors.mean(), 1.0)
    assert parts["trend"].isna().sum() == 12
    assert parts["trend"].iloc[:6].isna().all()
    assert parts["trend"].iloc[-6:].isna().all()


def test_additive_decomposition_handles_negative_values():
    table = make_growing(0.10, seed=0)
    table["profit"] = table["sales"] - 1200            # goes negative in places

    parts = decompose_monthly(table, "profit", model="additive").dropna()

    assert (table["profit"] < 0).any()
    assert np.allclose(parts["trend"] + parts["seasonal"] + parts["remainder"], parts["observed"])


def test_trend_growth_recovers_planted_growth():
    result = trend_growth(make_growing(0.10, seed=0), "sales", n_boot=1000)

    assert result["annual_growth_pct_ci_low"] < 10 < result["annual_growth_pct_ci_high"]
    assert result["annual_growth_pct_ci_low"] > 0


def test_trend_growth_interval_covers_zero_for_a_flat_series():
    result = trend_growth(make_growing(0.0, seed=1000), "sales", n_boot=1000)

    assert result["annual_growth_pct_ci_low"] < 0 < result["annual_growth_pct_ci_high"]


def test_trend_growth_needs_enough_months_and_positive_values():
    table = make_growing(0.10, seed=0)

    try:
        trend_growth(table.iloc[:18], "sales")
        assert False, "expected a ValueError for fewer than 24 months"
    except ValueError:
        pass

    table["bad"] = -1.0

    try:
        trend_growth(table, "bad", log=True)
        assert False, "expected a ValueError for a non-positive series"
    except ValueError:
        pass


# ----------------------------------------------------------------------
# Grouped trends and profit-change decomposition
# ----------------------------------------------------------------------

from analysis import monthly_summary_by, profit_change_decomposition  # noqa: E402


def make_two_year_lines():
    """Two groups over two years with a known profit story."""
    rows = []

    def add(year, group, sales, profit, order):
        rows.append(
            {
                "order_id": f"O{order}", "order_date": pd.Timestamp(f"{year}-03-15"),
                "customer_id": "C1", "category": group,
                "sales": sales, "profit": profit, "discount": 0.0
            }
        )

    add(2020, "A", 1000.0, 100.0, 1)      # margin 10%
    add(2021, "A", 1500.0, 120.0, 2)      # sales up 50%, margin down to 8%
    add(2020, "B", 500.0, 50.0, 3)        # margin 10%
    add(2021, "B", 400.0, 60.0, 4)        # sales down, margin up to 15%
    add(2021, "C", 200.0, 20.0, 5)        # new group in 2021

    return pd.DataFrame(rows)


def test_decomposition_effects_add_up_to_the_change():
    table = profit_change_decomposition(make_two_year_lines(), "category", 2020, 2021)

    assert np.allclose(table["sales_effect"] + table["margin_effect"], table["change"])
    assert np.isclose(table.loc["TOTAL", "change"], (120 + 60 + 20) - (100 + 50))


def test_decomposition_known_values():
    table = profit_change_decomposition(make_two_year_lines(), "category", 2020, 2021)

    # Group A: (1500 - 1000) * 10% = 50 from sales; 1500 * (8% - 10%) = -30 from margin
    assert np.isclose(table.loc["A", "sales_effect"], 50.0)
    assert np.isclose(table.loc["A", "margin_effect"], -30.0)

    # Group C is new in 2021: its whole change is a sales effect
    assert np.isclose(table.loc["C", "sales_effect"], 20.0)
    assert table.loc["C", "margin_effect"] == 0


def test_monthly_summary_by_lines_groups_up_on_the_same_months():
    df = make_two_year_lines()
    table = monthly_summary_by(df, "category", start="2020-01-01", end="2021-12-01")

    assert len(table.loc["A"]) == 24 and len(table.loc["B"]) == 24 and len(table.loc["C"]) == 24
    assert table.loc[("C", pd.Timestamp("2020-03-01")), "sales"] == 0
    assert np.isclose(table.loc[("A", pd.Timestamp("2021-03-01")), "sales"], 1500.0)
    assert np.isclose(table["sales"].sum(), df["sales"].sum())


def test_trend_growth_respects_gaps_in_time():
    """Dropping months must not change the time scale of the fitted trend."""
    full = make_growing(0.10, seed=5, years=5)
    gappy = full.drop(full.index[10:14])                 # four missing months

    result = trend_growth(gappy, "sales", n_boot=500)

    assert result["annual_growth_pct_ci_low"] < 10 < result["annual_growth_pct_ci_high"]
    assert 5 < result["annual_growth_pct"] < 15
