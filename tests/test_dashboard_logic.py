"""
Tests for src/dashboard_logic.py.

Run with:  python -m pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboard_logic import apply_filters, kpi_changes, kpi_summary  # noqa: E402


def make_lines():
    """Eight lines across two years, two regions, two categories."""
    return pd.DataFrame(
        {
            "order_id": ["A", "A", "B", "C", "D", "E", "E", "F"],
            "order_date": pd.to_datetime(
                ["2020-02-01", "2020-02-01", "2020-05-10", "2020-09-09",
                 "2021-01-15", "2021-03-03", "2021-03-03", "2021-07-07"]
            ),
            "region": ["West", "West", "East", "East", "West", "East", "East", "West"],
            "category": ["Furniture", "Technology", "Furniture", "Technology",
                         "Furniture", "Technology", "Furniture", "Technology"],
            "segment": ["Consumer", "Consumer", "Corporate", "Consumer",
                        "Corporate", "Consumer", "Consumer", "Corporate"],
            "sales": [100.0, 200.0, 300.0, 400.0, 150.0, 250.0, 350.0, 450.0],
            "profit": [10.0, -20.0, 30.0, 40.0, -15.0, 25.0, 35.0, 45.0],
            "discount": [0.0, 0.2, 0.0, 0.1, 0.4, 0.0, 0.1, 0.0]
        }
    )


def test_filters_combine_with_and():
    df = make_lines()

    kept = apply_filters(df, regions=["West"], categories=["Furniture"])

    assert len(kept) == 2
    assert set(kept["region"]) == {"West"} and set(kept["category"]) == {"Furniture"}


def test_filter_left_as_none_is_not_applied():
    df = make_lines()

    assert len(apply_filters(df)) == len(df)
    assert len(apply_filters(df, regions=None, years=[2021])) == 4


def test_year_and_discount_filters():
    df = make_lines()

    assert len(apply_filters(df, years=[2020])) == 4
    assert len(apply_filters(df, discount_range=(0.0, 0.1))) == 6
    assert len(apply_filters(df, discount_range=(0.2, 0.4))) == 2          # inclusive ends


def test_selecting_nothing_returns_no_rows():
    assert len(apply_filters(make_lines(), regions=[])) == 0


def test_kpi_summary_values():
    df = make_lines()
    kpis = kpi_summary(df)

    assert kpis["sales"] == 2200.0
    assert kpis["profit"] == 150.0
    assert np.isclose(kpis["profit_margin_pct"], 150 / 2200 * 100)
    assert kpis["orders"] == 6                       # A, B, C, D, E, F
    assert kpis["order_lines"] == 8
    assert np.isclose(kpis["average_discount_pct"], np.mean(df["discount"]) * 100)
    assert np.isclose(kpis["loss_making_share_pct"], 2 / 8 * 100)


def test_margin_is_a_ratio_of_sums_not_an_average_of_line_margins():
    df = make_lines()

    average_of_margins = (df["profit"] / df["sales"]).mean() * 100

    assert not np.isclose(kpi_summary(df)["profit_margin_pct"], average_of_margins)


def test_kpi_summary_of_an_empty_selection_does_not_fail():
    kpis = kpi_summary(make_lines().iloc[0:0])

    assert kpis["sales"] == 0 and kpis["orders"] == 0
    assert np.isnan(kpis["profit_margin_pct"])
    assert np.isnan(kpis["loss_making_share_pct"])


def test_kpi_changes_compare_latest_year_with_the_year_before():
    changes = kpi_changes(make_lines())

    assert changes["latest_year"] == 2021 and changes["previous_year"] == 2020

    sales_2020, sales_2021 = 1000.0, 1200.0
    assert np.isclose(changes["sales_pct"], (sales_2021 / sales_2020 - 1) * 100)

    margin_2020 = 60 / 1000 * 100
    margin_2021 = 90 / 1200 * 100
    assert np.isclose(changes["margin_pp"], margin_2021 - margin_2020)


def test_kpi_changes_is_none_without_a_previous_year():
    df = make_lines()

    assert kpi_changes(apply_filters(df, years=[2021])) is None
    assert kpi_changes(apply_filters(df, years=[2020, 2021]).iloc[0:0]) is None
