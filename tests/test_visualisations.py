"""
Smoke tests for src/visualisations.py.

Each plot function must return a Figure and must not raise or emit any
warning (for example seaborn deprecation warnings). Run with:
python -m pytest tests/
"""

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import visualisations as viz  # noqa: E402


def category_summary():
    return pd.DataFrame(
        {"profit_margin_pct": [12.0, 5.0, 2.0]},
        index=pd.Index(["Technology", "Office Supplies", "Furniture"], name="category")
    )


def subcategory_summary():
    return pd.DataFrame(
        {
            "category": ["Furniture", "Furniture", "Technology", "Technology"],
            "profit_margin_pct": [-8.0, 2.0, 15.0, 9.0]
        },
        index=pd.Index(["Tables", "Chairs", "Copiers", "Phones"], name="sub_category")
    )


def regional_performance():
    return pd.DataFrame(
        {
            "total_sales": [400.0, 300.0, 200.0, 100.0],
            "total_profit": [32.0, 18.0, 8.0, 1.0],
            "profit_margin_pct": [8.0, 6.0, 4.0, 1.0]
        },
        index=pd.Index(["West", "East", "South", "Central"], name="region")
    )


def discount_analysis():
    return pd.DataFrame(
        {
            "discount_band": ["0%", "1-20%", "21-32%", "33-50%", ">50%"],
            "average_profit": [60.0, 30.0, -20.0, -90.0, -150.0]
        }
    )


def customer_clusters():
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "total_sales": rng.uniform(100, 5000, 40),
            "total_profit": rng.normal(200, 150, 40),
            "cluster": rng.integers(0, 3, 40)
        }
    )


def margin_ci_table():
    return pd.DataFrame(
        {
            "profit_margin_pct": [8.0, 4.0, -3.0],
            "ci_low": [6.0, 1.0, -7.0],
            "ci_high": [10.0, 7.0, 1.0],
            "status": ["Outperforming", "In line with company", "Underperforming"]
        },
        index=pd.Index(["West", "East", "Central"], name="region")
    )


def margin_ci_table_with_thin_group():
    table = margin_ci_table()
    table.loc["Central", ["ci_low", "ci_high"]] = np.nan
    table.loc["Central", "status"] = "Too few lines to judge"
    return table


def share_table():
    return pd.DataFrame(
        {"sales_share_pct": [50.0, 30.0, 20.0], "profit_share_pct": [70.0, 35.0, -5.0]},
        index=pd.Index(["West", "East", "Central"], name="region")
    )


def margin_matrix():
    return pd.DataFrame(
        [[10.0, 5.0, np.nan], [2.0, -4.0, 8.0]],
        index=pd.Index(["West", "East"], name="region"),
        columns=pd.Index(["Furniture", "Office Supplies", "Technology"], name="category")
    )


CASES = {
    "plot_category_profit_margin": lambda: viz.plot_category_profit_margin(category_summary()),
    "plot_subcategory_profit_margin": lambda: viz.plot_subcategory_profit_margin(subcategory_summary()),
    "plot_discount_band_profitability": lambda: viz.plot_discount_band_profitability(discount_analysis()),
    "plot_regional_profit_margin": lambda: viz.plot_regional_profit_margin(regional_performance()),
    "plot_sales_profit_by_region": lambda: viz.plot_sales_profit_by_region(regional_performance()),
    "plot_customer_clusters": lambda: viz.plot_customer_clusters(customer_clusters()),
    "plot_confusion_matrix": lambda: viz.plot_confusion_matrix(np.array([[50, 10], [5, 35]])),
    "plot_margin_with_ci (vertical)": lambda: viz.plot_margin_with_ci(margin_ci_table(), company_margin=4.0),
    "plot_margin_with_ci (horizontal)": lambda: viz.plot_margin_with_ci(margin_ci_table(), company_margin=4.0, horizontal=True),
    "plot_margin_with_ci (no status, no reference)": lambda: viz.plot_margin_with_ci(margin_ci_table().drop(columns="status")),
    "plot_margin_with_ci (group without an interval)": lambda: viz.plot_margin_with_ci(margin_ci_table_with_thin_group(), company_margin=4.0),
    "plot_sales_vs_profit_share": lambda: viz.plot_sales_vs_profit_share(share_table()),
    "plot_margin_heatmap": lambda: viz.plot_margin_heatmap(margin_matrix())
}


def test_every_plot_returns_a_figure_without_warnings():
    for name, build in CASES.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            figure = build()

        assert isinstance(figure, Figure), f"{name} did not return a Figure"
        assert not caught, f"{name} raised warnings: {[str(w.message)[:80] for w in caught]}"

        plt.close(figure)


def test_plots_draw_onto_a_supplied_axes():
    figure, axes = plt.subplots()

    returned = viz.plot_regional_profit_margin(regional_performance(), ax=axes)

    assert returned is figure
    assert axes.get_title() == "Profit Margin by Region"

    plt.close(figure)


def test_regional_sales_and_profit_titles_follow_the_metric():
    figure = viz.plot_sales_profit_by_region(regional_performance(), metric="total_sales")

    assert figure.axes[0].get_title() == "Sales by Region"

    plt.close(figure)


def test_margin_plot_colours_points_by_status():
    figure = viz.plot_margin_with_ci(margin_ci_table(), company_margin=4.0)

    colours = {
        matplotlib.colors.to_hex(line.get_color())
        for line in figure.axes[0].get_lines()
        if line.get_marker() == "o"
    }

    assert matplotlib.colors.to_hex("firebrick") in colours
    assert matplotlib.colors.to_hex("seagreen") in colours

    plt.close(figure)


def test_margin_plot_labels_groups_in_order_of_margin():
    figure = viz.plot_margin_with_ci(margin_ci_table())

    labels = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]

    assert labels == ["West", "East", "Central"]

    plt.close(figure)
