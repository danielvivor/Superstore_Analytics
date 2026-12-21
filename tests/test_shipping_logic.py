"""
Tests for the shipping logic in src/dashboard_logic.py.

Run with:  python -m pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboard_logic import (  # noqa: E402
    describe_shipping,
    format_shipping_table,
    shipping_overview
)


def make_shipping_lines(seed=0):
    """
    Orders of two lines each. Planted: First Class earns a much lower margin,
    Same Day has only five orders, and profit does not depend on days to ship
    within a mode.
    """
    rng = np.random.default_rng(seed)
    rows = []
    number = 0

    plan = [
        ("Standard Class", 200, 0.12, (4, 7)),
        ("Second Class", 80, 0.12, (2, 5)),
        ("First Class", 60, 0.02, (1, 4)),
        ("Same Day", 5, 0.12, (0, 1))
    ]

    for mode, count, margin, (low, high) in plan:
        for _ in range(count):
            days = int(rng.integers(low, high))
            region = str(rng.choice(["West", "East"]))
            date = pd.Timestamp("2020-01-01") + pd.Timedelta(days=int(rng.integers(0, 300)))

            for _line in range(2):
                sales = float(rng.uniform(80, 120))

                rows.append(
                    {
                        "order_id": f"O{number}", "customer_id": f"C{number % 50}",
                        "order_date": date, "ship_mode": mode, "region": region,
                        "segment": "Consumer", "days_to_ship": days,
                        "sales": sales, "discount": 0.1,
                        "profit": sales * (margin + float(rng.normal(0, 0.02)))
                    }
                )

            number += 1

    return pd.DataFrame(rows)


def test_modes_are_measured_per_order():
    df = make_shipping_lines()
    overview = shipping_overview(df)

    by_mode = overview["by_mode"]

    assert by_mode.loc["Standard Class", "orders"] == 200
    assert by_mode["orders"].sum() == df["order_id"].nunique() == 345

    standard = df[df["ship_mode"] == "Standard Class"]
    manual = standard["profit"].sum() / standard["sales"].sum() * 100

    assert np.isclose(by_mode.loc["Standard Class", "profit_margin_pct"], manual)
    assert np.isclose(overview["company_margin"], df["profit"].sum() / df["sales"].sum() * 100)


def test_modes_are_ordered_from_fastest_to_slowest():
    by_mode = shipping_overview(make_shipping_lines())["by_mode"]

    assert by_mode.index[0] == "Same Day"
    assert by_mode["average_days_to_ship"].is_monotonic_increasing


def test_status_uses_order_level_intervals_and_a_minimum_size():
    by_mode = shipping_overview(make_shipping_lines())["by_mode"]

    assert by_mode.loc["Standard Class", "status"] == "Outperforming"
    assert by_mode.loc["First Class", "status"] == "Underperforming"
    assert by_mode.loc["Same Day", "status"] == "Too few orders to judge"
    assert by_mode.loc["Same Day", ["ci_low", "ci_high"]].isna().all()


def test_expedited_versus_standard():
    df = make_shipping_lines()
    service = shipping_overview(df)["service"]

    assert set(service.index) == {"Standard Class", "Expedited (all other modes)"}

    expedited = df[df["ship_mode"] != "Standard Class"]
    manual = expedited["profit"].sum() / expedited["sales"].sum() * 100

    assert np.isclose(service.loc["Expedited (all other modes)", "profit_margin_pct"], manual)
    assert service.loc["Expedited (all other modes)", "orders"] == 145


def test_days_table_and_overlap_between_mode_and_days():
    overview = shipping_overview(make_shipping_lines())

    assert overview["days_by_mode"].to_numpy().sum() == 345
    assert list(overview["days_by_mode"].index) == list(overview["by_mode"].index)
    assert overview["mode_days"]["effect_size"] == "large"


def test_speed_profit_is_reported_overall_and_within_each_mode():
    speed = shipping_overview(make_shipping_lines())["speed_profit"]

    assert "All orders" in speed.index
    assert "Within Standard Class" in speed.index
    assert abs(speed.loc["Within Standard Class", "coefficient"]) < 0.25       # no planted link


def test_regional_days_have_intervals():
    overview = shipping_overview(make_shipping_lines())

    regional = overview["regional_days"]

    assert set(regional.index) == {"East", "West"}
    assert (regional["ci_low"] < regional["mean"]).all() and (regional["mean"] < regional["ci_high"]).all()
    assert overview["regional_effect"] is not None


def test_captions_cover_speed_margin_thin_modes_and_expedited():
    text = " ".join(describe_shipping(shipping_overview(make_shipping_lines())))

    assert "Same Day is the fastest mode" in text
    assert "Standard Class the slowest" in text
    assert "Clearly below the overall margin" in text and "First Class" in text
    assert "Too few orders to judge: Same Day" in text
    assert "Expedited modes earn a margin of" in text
    assert "Ship mode largely determines days to ship" in text


def test_a_single_ship_mode_and_region_do_not_break_anything():
    df = make_shipping_lines()
    one = df[(df["ship_mode"] == "Standard Class") & (df["region"] == "West")]

    overview = shipping_overview(one)
    sentences = describe_shipping(overview)

    assert overview["mode_days"] is None
    assert overview["regional_effect"] is None
    assert len(overview["service"]) == 1
    assert not any("Expedited" in sentence for sentence in sentences)


def test_table_formatting():
    by_mode = shipping_overview(make_shipping_lines())["by_mode"]

    shown = format_shipping_table(by_mode)

    assert shown.index.name == "Ship mode"
    assert shown.loc["Standard Class", "Average discount (%)"] == 10.0
    assert "Loss-making orders (%)" in shown.columns
    assert "Status" in shown.columns
