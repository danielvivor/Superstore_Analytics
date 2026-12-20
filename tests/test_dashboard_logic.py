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


# ----------------------------------------------------------------------
# Group overview, captions and margin matrix
# ----------------------------------------------------------------------

from dashboard_logic import describe_groups, format_group_table, group_overview, margin_matrix  # noqa: E402


def make_regions(seed=0):
    """Three regions with clearly different margins and one tiny region."""
    rng = np.random.default_rng(seed)

    rows = []
    order = 0

    for region, margin, count in [("Good", 0.25, 400), ("Typical", 0.10, 400), ("Poor", -0.15, 400), ("Tiny", 0.0, 3)]:
        for _ in range(count):
            sales = float(np.exp(rng.normal(4, 0.5)))
            rows.append(
                {
                    "order_id": f"O{order // 2}",
                    "order_date": pd.Timestamp("2020-06-01"),
                    "region": region,
                    "category": "Furniture" if order % 2 else "Technology",
                    "segment": "Consumer",
                    "sales": sales,
                    "profit": sales * (margin + float(rng.normal(0, 0.05))),
                    "discount": 0.0
                }
            )
            order += 1

    return pd.DataFrame(rows)


def test_group_overview_basics():
    df = make_regions()
    table, company = group_overview(df, "region")

    assert np.isclose(company, df["profit"].sum() / df["sales"].sum() * 100)
    assert np.isclose(table["sales_share_pct"].sum(), 100)
    assert np.isclose(table["profit_share_pct"].sum(), 100)

    good = df[df["region"] == "Good"]
    assert np.isclose(table.loc["Good", "profit_margin_pct"], good["profit"].sum() / good["sales"].sum() * 100)
    assert table.loc["Good", "orders"] == good["order_id"].nunique()


def test_group_overview_status_uses_the_interval():
    table, _ = group_overview(make_regions(), "region")

    assert table.loc["Good", "status"] == "Outperforming"
    assert table.loc["Poor", "status"] == "Underperforming"
    assert table.loc["Tiny", "status"] == "Too few lines to judge"    # three lines: no honest interval
    assert table.loc[["Good", "Poor"], ["ci_low", "ci_high"]].notna().all().all()
    assert table.loc["Tiny", ["ci_low", "ci_high"]].isna().all()


def test_group_overview_follows_the_selection():
    df = make_regions()
    _, company_all = group_overview(df, "region")
    _, company_good = group_overview(df[df["region"] == "Good"], "region")

    assert not np.isclose(company_all, company_good)


def test_describe_groups_names_the_extremes_and_the_laggards():
    table, company = group_overview(make_regions(), "region")

    text = " ".join(describe_groups(table, company, noun="region"))

    assert "Highest margin: Good" in text
    assert "Lowest: Poor" in text
    assert "Poor" in text.split("Clearly below")[1]


def test_describe_groups_handles_one_group_and_no_underperformers():
    df = make_regions()
    table, company = group_overview(df[df["region"] == "Good"], "region")

    sentences = describe_groups(table, company, noun="region")

    assert sentences[0].startswith("Only one region")
    assert any("No region is clearly below" in sentence for sentence in sentences)


def test_margin_matrix_is_a_ratio_of_sums_and_blank_where_nothing_sold():
    df = make_lines()
    matrix = margin_matrix(df, "region", "category")

    west_furniture = df[(df["region"] == "West") & (df["category"] == "Furniture")]
    expected = west_furniture["profit"].sum() / west_furniture["sales"].sum() * 100

    assert np.isclose(matrix.loc["West", "Furniture"], expected)

    trimmed = df[~((df["region"] == "East") & (df["category"] == "Furniture"))]
    assert np.isnan(margin_matrix(trimmed, "region", "category").loc["East", "Furniture"])


def test_minimum_lines_can_be_changed():
    table, _ = group_overview(make_regions(), "region", min_lines=2)

    assert table.loc["Tiny", "status"] != "Too few lines to judge"


def test_describe_groups_mentions_groups_with_too_few_lines():
    table, company = group_overview(make_regions(), "region")

    text = " ".join(describe_groups(table, company, noun="region"))

    assert "Too few order lines to judge: Tiny" in text


def test_format_group_table_renames_orders_and_rounds():
    table, _ = group_overview(make_regions(), "region")

    shown = format_group_table(table, "Region")

    assert shown.index.name == "Region"
    assert list(shown.columns)[:3] == ["Sales", "Profit", "Margin (%)"]
    assert "Status" in shown.columns
    assert (shown["Margin (%)"] == shown["Margin (%)"].round(1)).all()
    assert len(shown) == len(table)


# ----------------------------------------------------------------------
# Products
# ----------------------------------------------------------------------

from dashboard_logic import csv_bytes, format_product_table, product_lists  # noqa: E402


def make_product_lines():
    rows = []

    def add(product, profits, sales=100.0):
        for profit in profits:
            rows.append(
                {
                    "product_id": product, "product_name": f"{product} name",
                    "category": "Furniture", "sub_category": "Tables",
                    "sales": sales, "profit": float(profit), "discount": 0.2
                }
            )

    add("LOSER", [-10] * 6)
    add("MIXED", [-50] * 3 + [10] * 3)
    add("THIN", [-20] * 3)
    for number in range(1, 7):
        add(f"GOOD{number}", [100 * (0.10 + 0.05 * number)] * 6)

    return pd.DataFrame(rows)


def test_product_lists_find_the_planted_losers_and_ignore_thin_products():
    result = product_lists(make_product_lines())

    assert set(result["consistent"].index) == {"LOSER", "MIXED"}
    assert result["assessed"] == 8                            # THIN has only 3 lines
    assert result["classified"].loc["THIN", "recommendation"] == "Not assessed (too few lines)"
    assert result["concentration"]["n_loss_products"] == 3
    assert "cumulative_share" not in result["concentration"]


def test_product_lists_follow_the_selection():
    df = make_product_lines()

    narrow = df[df["product_id"] != "LOSER"]

    assert set(product_lists(narrow)["consistent"].index) == {"MIXED"}


def test_format_product_table_shows_discount_as_a_percentage():
    result = product_lists(make_product_lines())

    shown = format_product_table(result["classified"])

    assert shown.index.name == "Product ID"
    assert "Recommendation" in shown.columns
    assert np.isclose(shown.loc["LOSER", "Average discount (%)"], 20.0)
    assert shown.loc["LOSER", "Margin (%)"] == -10.0


def test_csv_bytes_round_trips():
    import io

    result = product_lists(make_product_lines())
    shown = format_product_table(result["consistent"])

    data = csv_bytes(shown)

    assert isinstance(data, bytes)

    loaded = pd.read_csv(io.BytesIO(data), index_col=0)
    assert list(loaded.index) == list(shown.index)
    assert list(loaded.columns) == list(shown.columns)
