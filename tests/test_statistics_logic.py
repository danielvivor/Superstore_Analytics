"""
Tests for statistics_overview and its captions in src/dashboard_logic.py.

Run with:  python -m pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboard_logic import (  # noqa: E402
    describe_statistics,
    format_statistics_summary,
    statistics_overview
)


def make_lines(n_orders=1300, seed=0, region_effect=True, category_effect=0.0):
    """
    Order lines with planted effects:
    - margin falls by 0.5 for each unit of discount,
    - West earns 8 points more and East 8 points less (when region_effect),
    - category adds ``category_effect`` to Technology's margin,
    - segment and ship mode have no effect and days to ship is unrelated to profit.
    """
    rng = np.random.default_rng(seed)
    rows = []
    shift = {"West": 0.08, "East": -0.08, "South": 0.0, "Central": 0.0}

    for number in range(n_orders):
        customer = int(rng.integers(0, 250))
        region = str(rng.choice(["West", "East", "South", "Central"]))
        mode = str(rng.choice(["Standard Class", "Second Class", "First Class"]))
        days = int(rng.integers(1, 7))
        date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(rng.integers(0, 700)))

        for _ in range(int(rng.integers(1, 4))):
            discount = float(rng.choice([0.0, 0.0, 0.1, 0.2, 0.4]))
            category = str(rng.choice(["Furniture", "Technology"]))
            sales = float(np.exp(rng.normal(4, 0.5)))

            margin = (
                0.20 - 0.5 * discount
                + (shift[region] if region_effect else 0.0)
                + (category_effect if category == "Technology" else 0.0)
                + float(rng.normal(0, 0.05))
            )

            rows.append(
                {
                    "order_id": f"O{number}", "customer_id": f"C{customer}",
                    "order_date": date, "region": region, "ship_mode": mode,
                    "segment": ["Consumer", "Corporate", "Home Office"][customer % 3],
                    "category": category, "sub_category": "Tables" if category == "Furniture" else "Phones",
                    "days_to_ship": days, "sales": sales, "discount": discount,
                    "profit": sales * margin
                }
            )

    return pd.DataFrame(rows)


def test_planted_effects_are_found_and_planted_nulls_are_not():
    summary = statistics_overview(make_lines())["summary"]

    assert summary.loc["Discount vs profit", "decision"] == "Reject H0"
    assert summary.loc["Region: profit differs", "decision"] == "Reject H0"

    for question in ["Customer segment: profit differs", "Ship mode: profit differs", "Shipping time vs profit (orders)"]:
        assert summary.loc[question, "decision"] == "Fail to reject H0", question


def test_holm_adjustment_never_lowers_a_p_value():
    summary = statistics_overview(make_lines())["summary"]

    assert (summary["p_adjusted_holm"] >= summary["p_value"] - 1e-15).all()
    assert (summary["p_adjusted_holm"] <= 1).all()


def test_discount_effect_after_controls_is_reported_with_its_size():
    overview = statistics_overview(make_lines())

    row = overview["summary"].loc["Discount after controls (margin)"]

    assert "pp per +10 pp discount" in row["statistic"]
    assert row["decision"] == "Reject H0"
    assert row["effect_size"].endswith("(partial Spearman)")
    assert row["practically_meaningful"] == "Yes"

    change = overview["controlled"].iloc[-1]["margin_change_pp_per_10pp_discount"]
    assert -5.5 < change < -4.5                            # planted: -0.5 per unit = -5 pp per 10 points


def test_dunn_names_the_regions_that_differ():
    dunn = statistics_overview(make_lines())["dunn"]["Region"]

    significant = {tuple(sorted((r.group_1, r.group_2))) for r in dunn[dunn["significant"]].itertuples()}

    assert ("East", "West") in significant
    assert ("Central", "South") not in significant


def test_group_tests_are_repeated_on_orders_and_customers():
    robustness = statistics_overview(make_lines())["robustness"]

    assert set(robustness.index) == {"Region (orders)", "Ship mode (orders)", "Customer segment (customers)"}
    assert robustness.loc["Region (orders)", "same_conclusion_as_line_level"]


def test_a_single_region_is_skipped_with_a_note():
    df = make_lines()
    one = df[df["region"] == "West"]

    overview = statistics_overview(one)

    assert "Region: profit differs" not in overview["summary"].index
    assert any("Region: only one group" in note for note in overview["notes"])
    assert "Region (orders)" not in overview["robustness"].index


def test_too_few_customers_for_the_controlled_model_is_a_note_not_an_error():
    df = make_lines()
    df = df[df["customer_id"].isin(df["customer_id"].unique()[:5])]

    overview = statistics_overview(df)

    assert overview["controlled"] is None
    assert "Discount after controls (margin)" not in overview["summary"].index
    assert any("at least 10 customers" in note for note in overview["notes"])


def test_significant_but_negligible_effects_are_called_out():
    big = make_lines(n_orders=14000, seed=3, region_effect=False, category_effect=0.012)

    overview = statistics_overview(big)
    summary = overview["summary"]

    category = summary.loc["Category: profit differs"]

    assert category["decision"] == "Reject H0"
    assert category["practically_meaningful"] == "Small or negligible"

    text = " ".join(describe_statistics(overview))
    assert "Significant but small or negligible" in text
    assert "Category: profit differs" in text.split("Significant but small or negligible")[1]


def test_captions_cover_counts_nulls_pairs_and_robustness():
    text = " ".join(describe_statistics(statistics_overview(make_lines())))

    assert "tests are significant after Holm correction" in text
    assert "Not significant:" in text and "not that there is none" in text
    assert "pairs that differ" in text
    assert "gives the same conclusions" in text
    assert "after comparing like with like" in text


def test_summary_formatting_makes_readable_p_values():
    summary = statistics_overview(make_lines())["summary"]

    shown = format_statistics_summary(summary)

    assert shown.index.name == "Question"
    assert shown["p-value"].map(type).eq(str).all()
    assert "p-value (Holm-adjusted)" in shown.columns
