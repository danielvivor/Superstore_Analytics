"""
Tests for the product helpers in src/analysis.py:
product_summary, consistently_loss_making, classify_products,
loss_concentration.

Run with:  python -m pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from analysis import (  # noqa: E402
    classify_products,
    consistently_loss_making,
    loss_concentration,
    product_summary
)


def make_products():
    """
    Products with hand-planted outcomes (each line has sales of 100):

    L1  6 lines, every line loses 10              -> consistently loss-making
    L2  6 lines, 3 lose 50 and 3 earn 10          -> total -120, 50% of lines lose
    M1  6 lines, 2 lose 50 and 4 earn 10          -> total -60 but only 33% of lines lose
    S1  4 lines, every line loses 20              -> loss-making but too few lines
    W1..W8  6 lines, margins 14% to 42%           -> profitable
    """
    rows = []

    def add(product, profits):
        for profit in profits:
            rows.append(
                {
                    "product_id": product,
                    "product_name": f"{product} name",
                    "category": "Furniture",
                    "sub_category": "Tables",
                    "sales": 100.0,
                    "profit": float(profit),
                    "discount": 0.1
                }
            )

    add("L1", [-10] * 6)
    add("L2", [-50] * 3 + [10] * 3)
    add("M1", [-50] * 2 + [10] * 4)
    add("S1", [-20] * 4)

    for number in range(1, 9):
        add(f"W{number}", [100 * (0.10 + 0.04 * number)] * 6)

    return pd.DataFrame(rows)


def test_product_summary_totals_margin_and_loss_share():
    table = product_summary(make_products())

    assert table.loc["L2", "order_lines"] == 6
    assert table.loc["L2", "total_sales"] == 600.0
    assert table.loc["L2", "total_profit"] == -120.0
    assert np.isclose(table.loc["L2", "profit_margin_pct"], -20.0)
    assert np.isclose(table.loc["L2", "loss_line_share_pct"], 50.0)
    assert np.isclose(table.loc["L2", "average_discount"], 0.1)
    assert table.loc["L2", "product_name"] == "L2 name"


def test_product_summary_is_sorted_worst_first_and_covers_every_product():
    table = product_summary(make_products())

    assert len(table) == 12
    assert table["total_profit"].is_monotonic_increasing
    assert table.index[0] == "L2"


def test_product_summary_falls_back_to_the_name_when_there_is_no_id():
    df = make_products().drop(columns="product_id")

    table = product_summary(df)

    assert len(table) == 12
    assert "L1 name" in table.index


def test_consistently_loss_making_follows_the_brd_definition():
    table = product_summary(make_products())

    result = consistently_loss_making(table, min_lines=5, min_loss_share_pct=50)

    assert set(result.index) == {"L1", "L2"}          # M1: only 33% of lines lose; S1: only 4 lines
    assert result.index[0] == "L2"                     # biggest loss first


def test_consistent_loss_rule_parameters_matter():
    table = product_summary(make_products())

    looser = consistently_loss_making(table, min_lines=5, min_loss_share_pct=30)
    shorter = consistently_loss_making(table, min_lines=4, min_loss_share_pct=50)

    assert "M1" in looser.index
    assert "S1" in shorter.index


def test_classification_labels():
    table = product_summary(make_products())

    classified, cutoffs = classify_products(table)

    assert classified.loc["L1", "recommendation"] == "Review: consistently loss-making"
    assert classified.loc["L2", "recommendation"] == "Review: consistently loss-making"
    assert classified.loc["M1", "recommendation"] == "Review: low margin, material sales"
    assert classified.loc["S1", "recommendation"] == "Not assessed (too few lines)"
    assert classified.loc["W8", "recommendation"] == "Promote"
    assert classified.loc["W4", "recommendation"] == "Maintain"
    assert cutoffs["min_lines"] == 5


def test_promoted_products_are_profitable_and_have_high_margins():
    table = product_summary(make_products())

    classified, cutoffs = classify_products(table)
    promoted = classified[classified["recommendation"] == "Promote"]

    assert len(promoted) > 0
    assert (promoted["total_profit"] > 0).all()
    assert (promoted["profit_margin_pct"] >= cutoffs["promote_margin_pct"]).all()


def test_loss_concentration_counts_products_behind_half_and_most_of_the_loss():
    table = product_summary(make_products())

    result = loss_concentration(table)

    # Net losses: L2 -120, S1 -80, L1 -60, M1 -60 (total -320)
    assert result["n_loss_products"] == 4
    assert np.isclose(result["total_loss"], -320.0)
    assert result["products_for_50pct"] == 2
    assert result["products_for_80pct"] == 3
    assert np.isclose(result["top10_share_pct"], 100.0)


def test_loss_concentration_with_no_losses():
    table = product_summary(make_products())
    profitable = table[table["total_profit"] > 0]

    result = loss_concentration(profitable)

    assert result["n_loss_products"] == 0
    assert result["products_for_50pct"] == 0
