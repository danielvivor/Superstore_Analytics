"""
Tests for the customer logic in src/dashboard_logic.py: segment overview,
segment discount response and behavioural clusters.

Run with:  python -m pytest tests/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dashboard_logic import (  # noqa: E402
    behavioural_clusters,
    cluster_actions,
    describe_groups,
    describe_segment_discounts,
    describe_structure,
    format_cluster_profile,
    format_segment_table,
    segment_discount_response,
    segment_overview
)

REFERENCE = pd.Timestamp("2021-01-01")


class Builder:
    """Builds order lines customer by customer, with planted behaviour."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.rows = []

    def customer(self, customer_id, segment, orders, last_days_ago, sales_per_order, margin,
                 discount=0.0, margin_slope=0.0):
        for number in range(orders):
            sales = sales_per_order * float(self.rng.uniform(0.8, 1.2))
            line_discount = discount if np.isscalar(discount) else float(self.rng.choice(discount))

            self.rows.append(
                {
                    "customer_id": customer_id,
                    "segment": segment,
                    "order_id": f"{customer_id}-{number}",
                    "order_date": REFERENCE - pd.Timedelta(days=int(last_days_ago + 40 * number)),
                    "quantity": 2,
                    "sales": sales,
                    "discount": line_discount,
                    "profit": sales * (margin + margin_slope * line_discount + float(self.rng.normal(0, 0.02)))
                }
            )

    def frame(self):
        return pd.DataFrame(self.rows)


def segment_data():
    builder = Builder()

    for segment, margin in [("Consumer", 0.15), ("Corporate", 0.15), ("Home Office", -0.05)]:
        for number in range(60):
            builder.customer(f"{segment[:3]}{number}", segment, orders=3, last_days_ago=30, sales_per_order=300, margin=margin)

    for number in range(5):
        builder.customer(f"TINY{number}", "Tiny", orders=3, last_days_ago=30, sales_per_order=300, margin=0.0)

    return builder.frame()


def test_segment_overview_measures_each_segment_per_customer():
    df = segment_data()
    table, company = segment_overview(df)

    consumer = df[df["segment"] == "Consumer"]
    per_customer = consumer.groupby("customer_id")["profit"].sum()

    assert table.loc["Consumer", "customers"] == 60
    assert np.isclose(table.loc["Consumer", "mean_profit_per_customer"], per_customer.mean())
    assert np.isclose(table.loc["Consumer", "median_profit_per_customer"], per_customer.median())
    assert np.isclose(table.loc["Consumer", "profit_margin_pct"], consumer["profit"].sum() / consumer["sales"].sum() * 100)
    assert np.isclose(table["sales_share_pct"].sum(), 100)
    assert np.isclose(company, df["profit"].sum() / df["sales"].sum() * 100)


def test_segment_status_uses_customer_level_intervals_and_a_minimum_size():
    table, _ = segment_overview(segment_data())

    assert table.loc["Consumer", "status"] == "Outperforming"
    assert table.loc["Home Office", "status"] == "Underperforming"
    assert table.loc["Tiny", "status"] == "Too few customers to judge"
    assert table.loc["Tiny", ["ci_low", "ci_high", "mean_ci_low", "mean_ci_high"]].isna().all()
    assert table.loc["Consumer", "mean_ci_low"] < table.loc["Consumer", "mean_profit_per_customer"] < table.loc["Consumer", "mean_ci_high"]


def test_segment_captions_name_thin_segments_in_customers():
    table, company = segment_overview(segment_data())

    text = " ".join(describe_groups(table, company, noun="segment", unit="customers"))

    assert "Too few customers to judge: Tiny" in text
    assert "Home Office" in text.split("Clearly below")[1]


def test_segment_table_has_friendly_columns():
    table, _ = segment_overview(segment_data())

    shown = format_segment_table(table)

    assert shown.index.name == "Segment"
    assert "Mean profit per customer" in shown.columns
    assert "Status" in shown.columns


def test_segment_discount_response_flags_the_segment_that_behaves_differently():
    builder = Builder(seed=3)

    for segment, slope in [("Consumer", -0.7), ("Corporate", -0.7), ("Home Office", 0.0)]:
        for number in range(80):
            builder.customer(
                f"{segment[:3]}{number}", segment, orders=3, last_days_ago=30, sales_per_order=300,
                margin=0.20, discount=[0.0, 0.1, 0.2, 0.4], margin_slope=slope
            )

    response = segment_discount_response(builder.frame())

    table = response["table"]
    differences = response["differences"]

    assert table.loc["Consumer", "profit_rho"] < -0.5
    assert abs(table.loc["Home Office", "profit_rho"]) < 0.2

    flagged = {tuple(sorted((r.group_1, r.group_2))) for r in differences[differences["significant"]].itertuples()}
    assert ("Consumer", "Home Office") in flagged
    assert ("Consumer", "Corporate") not in flagged

    assert "differ significantly" in " ".join(describe_segment_discounts(response))


def cluster_data(seed=1):
    builder = Builder(seed)
    rng = np.random.default_rng(seed)
    segments = ["Consumer", "Corporate", "Home Office"]

    for number in range(40):
        builder.customer(f"CH{number}", segments[number % 3], orders=10, last_days_ago=int(rng.integers(5, 25)),
                         sales_per_order=600, margin=0.15)
        builder.customer(f"LA{number}", segments[number % 3], orders=3, last_days_ago=int(rng.integers(650, 750)),
                         sales_per_order=500, margin=0.10)
        builder.customer(f"LO{number}", segments[number % 3], orders=1, last_days_ago=int(rng.integers(200, 350)),
                         sales_per_order=150, margin=0.10)

    return builder.frame()


def test_clusters_recover_three_planted_behaviours():
    result = behavioural_clusters(cluster_data(), reference_date=REFERENCE + pd.Timedelta(days=1), n_stability=5)

    assert result["k"] == 3
    assert result["silhouette"] > 0.5
    assert result["stability_mean"] > 0.9

    names = set(result["customers"]["cluster_name"])
    assert "Champions" in names and "Low-value" in names
    assert names & {"Lapsed", "High-value, lapsing"}

    champions = result["customers"][result["customers"]["cluster_name"] == "Champions"]
    assert champions.index.str.startswith("CH").all()
    assert len(champions) == 40


def test_cluster_outputs_are_consistent():
    result = behavioural_clusters(cluster_data(), reference_date=REFERENCE + pd.Timedelta(days=1), n_stability=3)

    profile = result["profile"]
    customers = result["customers"]

    assert profile["customers"].sum() == len(customers) == 120
    assert np.isclose(profile["share_of_customers_pct"].sum(), 100)
    assert set(result["z_means"].index) == set(profile.index)
    assert list(result["pca"].columns) == ["PC1", "PC2", "cluster_name"]
    assert len(result["pca"]) == len(customers)
    assert np.allclose(result["segment_mix"].sum(axis=1), 100)
    assert 0 <= result["cramers_v"] <= 1
    assert result["cramers_v"] < 0.3                       # segments were assigned independently of behaviour


def test_clusters_need_enough_customers():
    small = cluster_data()
    small = small[small["customer_id"].isin(small["customer_id"].unique()[:20])]

    assert behavioural_clusters(small, reference_date=REFERENCE) is None


def test_cluster_actions_and_structure_wording():
    result = behavioural_clusters(cluster_data(), reference_date=REFERENCE + pd.Timedelta(days=1), n_stability=3)

    actions = cluster_actions(result["profile"])

    assert len(actions) == len(result["profile"])
    assert any(action.startswith("Champions:") and "retention" in action for action in actions)

    sentence = describe_structure(result)
    assert "strong structure" in sentence and "stable" in sentence


def test_cluster_profile_formatting():
    result = behavioural_clusters(cluster_data(), reference_date=REFERENCE + pd.Timedelta(days=1), n_stability=3)

    shown = format_cluster_profile(result["profile"])

    assert shown.index.name == "Cluster"
    assert "Share of profit (%)" in shown.columns
    assert np.isclose(shown["Share of customers (%)"].sum(), 100, atol=0.5)
