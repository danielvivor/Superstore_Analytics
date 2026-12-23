"""
Tests for trend_overview and its captions in src/dashboard_logic.py.

Run with:  python -m pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboard_logic import (  # noqa: E402
    describe_trends,
    format_growth_table,
    format_yearly_table,
    trend_overview
)

FIRST_ORDER = pd.Timestamp("2018-01-02")
LAST_ORDER = pd.Timestamp("2021-12-29")


def make_trend_lines(seed=0, years=4):
    """
    Four years of single-line orders: about 10% growth a year in order
    numbers, a seasonal pattern peaking in November, 10% margin.
    """
    rng = np.random.default_rng(seed)
    rows = []
    number = 0

    for t, month in enumerate(pd.date_range("2018-01-01", periods=12 * years, freq="MS")):
        pattern = 1 + 0.3 * np.cos(2 * np.pi * (month.month - 11) / 12)
        count = int(round(60 * 1.10 ** (t / 12) * pattern * rng.normal(1, 0.04)))

        for _ in range(count):
            sales = float(rng.normal(100, 10))

            rows.append(
                {
                    "order_id": f"O{number}",
                    "customer_id": f"C{number % 80}",
                    "order_date": month + pd.Timedelta(days=int(rng.integers(0, 27))),
                    "sales": sales,
                    "profit": sales * (0.10 + float(rng.normal(0, 0.03))),
                    "discount": 0.1,
                    "category": str(rng.choice(["Furniture", "Technology"])),
                    "region": str(rng.choice(["West", "East"])),
                    "segment": str(rng.choice(["Consumer", "Corporate"]))
                }
            )
            number += 1

    return pd.DataFrame(rows)


def overview_of(df, **kwargs):
    return trend_overview(df, FIRST_ORDER, LAST_ORDER, n_perm=500, n_boot=300, **kwargs)


def test_recovers_planted_growth_and_seasonality():
    overview = overview_of(make_trend_lines())

    sales = overview["growth"].loc["Sales"]

    assert sales["ci_low"] < 10 < sales["ci_high"]
    assert sales["trend"] == "rising"

    tests = overview["seasonality"]["tests"]
    assert tests.loc["orders", "p_value"] < 0.05
    assert overview["seasonality"]["consistency"]["orders"].mean() >= 0.5
    assert overview["seasonality"]["index_orders"]["index"].idxmax() == 11


def test_yearly_table_and_complete_years():
    overview = overview_of(make_trend_lines())

    yearly = overview["yearly"]

    assert overview["complete_years"] == [2018, 2019, 2020, 2021]
    assert list(yearly.index) == [2018, 2019, 2020, 2021]
    assert yearly["sales_change_pct"].iloc[1:].between(0, 25).all()
    assert np.isclose(yearly["profit_margin_pct"].iloc[0], 10, atol=1.0)


def test_partly_covered_months_at_the_edges_of_the_full_data_are_left_out():
    df = make_trend_lines()

    overview = trend_overview(
        df, pd.Timestamp("2018-01-20"), pd.Timestamp("2021-12-10"), n_perm=200, n_boot=100
    )

    assert overview["monthly"].index.min() == pd.Timestamp("2018-02-01")
    assert overview["monthly"].index.max() == pd.Timestamp("2021-11-01")
    assert len(overview["monthly"]) == 46
    assert overview["complete_years"] == [2019, 2020]


def test_one_year_is_too_short_for_seasonality_and_growth():
    df = make_trend_lines()
    one_year = df[df["order_date"].dt.year == 2019]

    overview = overview_of(one_year)

    assert overview["seasonality"] is None
    assert overview["growth"] is None
    assert overview["decomposition"] is None
    assert len(overview["monthly"]) == 12
    assert any("two complete calendar years" in note for note in overview["notes"])
    assert any("24 months" in note for note in overview["notes"])


def test_skipping_a_year_is_flagged_instead_of_giving_a_misleading_trend():
    df = make_trend_lines()
    gappy = df[df["order_date"].dt.year.isin([2018, 2020])]

    overview = overview_of(gappy)

    assert overview["empty_months"] == 12
    assert overview["seasonality"] is None
    assert overview["growth"] is None
    assert any("no orders" in note for note in overview["notes"])


def test_drivers_split_the_profit_change_and_add_up():
    df = make_trend_lines()
    overview = overview_of(df)

    drivers = overview["drivers"]
    table = drivers["tables"]["Category"]

    profit_a = df[df["order_date"].dt.year == drivers["year_a"]]["profit"].sum()
    profit_b = df[df["order_date"].dt.year == drivers["year_b"]]["profit"].sum()

    assert np.isclose(table.loc["TOTAL", "change"], profit_b - profit_a)
    assert np.allclose(table["sales_effect"] + table["margin_effect"], table["change"])
    assert set(drivers["tables"]) == {"Category", "Region", "Customer segment"}


def test_captions_state_the_findings():
    text = " ".join(describe_trends(overview_of(make_trend_lines())))

    assert "48 complete months from Jan 2018 to Dec 2021" in text
    assert "dependable seasonal pattern" in text
    assert "Underlying trend with seasonality held fixed" in text
    assert "Profit changed by" in text


def test_an_empty_selection_returns_a_note_not_an_error():
    overview = overview_of(make_trend_lines().iloc[0:0])

    assert overview["seasonality"] is None
    assert describe_trends(overview) == ["No orders fall in the complete months of the selection."]


def test_formatters():
    overview = overview_of(make_trend_lines())

    growth = format_growth_table(overview["growth"])
    yearly = format_yearly_table(overview["yearly"])

    assert growth.index.name == "Measure" and "95% low" in growth.columns
    assert yearly.index.name == "Year" and "Margin (%)" in yearly.columns
