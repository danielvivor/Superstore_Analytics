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


def by_level_table():
    return pd.DataFrame(
        {
            "total_profit": [900.0, 400.0, 150.0, -80.0, -300.0],
            "profit_margin_pct": [25.0, 18.0, 10.0, -4.0, -17.0]
        },
        index=pd.Index([0.0, 0.1, 0.2, 0.4, 0.6], name="discount")
    )


def low_vs_high_table():
    return pd.DataFrame(
        {
            "margin_low_discount_pct": [12.0, 8.0, 15.0],
            "margin_high_discount_pct": [-20.0, np.nan, 2.0]
        },
        index=pd.Index(["Tables", "Chairs", "Phones"], name="sub_category")
    )


def segment_mean_table():
    return pd.DataFrame(
        {
            "mean_profit": [220.0, 140.0, 60.0],
            "ci_low": [150.0, 80.0, np.nan],
            "ci_high": [290.0, 200.0, np.nan],
            "median_profit": [90.0, 70.0, 20.0]
        },
        index=pd.Index(["Consumer", "Corporate", "Home Office"], name="segment")
    )


def cluster_points():
    rng = np.random.default_rng(1)
    return pd.DataFrame(
        {
            "PC1": rng.normal(size=30),
            "PC2": rng.normal(size=30),
            "cluster_name": np.where(np.arange(30) % 2 == 0, "Champions", "Core")
        }
    )


def cluster_z_means():
    return pd.DataFrame(
        [[-1.0, 1.2, 1.1, 1.0], [0.8, -0.9, -0.7, -0.6]],
        index=["Champions", "Lapsed"],
        columns=["recency_days", "frequency", "monetary_sales", "monetary_profit"]
    )


def mode_by_days():
    return pd.DataFrame(
        [[0, 0, 5, 20, 40, 10], [0, 8, 30, 12, 0, 0], [40, 0, 0, 0, 0, 0]],
        index=pd.Index(["Standard Class", "First Class", "Same Day"], name="ship_mode"),
        columns=pd.Index([2, 3, 4, 5, 6, 7], name="days_to_ship")
    )


def monthly_table():
    months = pd.date_range("2019-01-01", periods=30, freq="MS")
    rng = np.random.default_rng(2)

    return pd.DataFrame(
        {
            "orders": rng.integers(40, 80, 30),
            "sales": rng.uniform(4000, 9000, 30),
            "profit": rng.normal(600, 300, 30),
            "profit_margin_pct": rng.normal(9, 3, 30)
        },
        index=months
    )


def seasonal_table():
    months = np.arange(1, 13)
    centre = 100 + 25 * np.cos(2 * np.pi * (months - 11) / 12)

    return pd.DataFrame(
        {"index": centre, "min": centre - 10, "max": centre + 10},
        index=pd.Index(months, name="month")
    )


def decomposition_frame():
    months = pd.date_range("2019-01-01", periods=30, freq="MS")
    base = np.linspace(100, 160, 30)

    return pd.DataFrame(
        {
            "observed": base * 1.05,
            "trend": np.r_[np.full(6, np.nan), base[6:24], np.full(6, np.nan)],
            "seasonally_adjusted": base
        },
        index=months
    )


def change_table():
    return pd.DataFrame(
        {"sales_effect": [-80.0, 40.0, 120.0], "margin_effect": [-30.0, 10.0, -20.0]},
        index=pd.Index(["Furniture", "Office Supplies", "Technology"], name="category")
    ).pipe(lambda table: pd.concat([table, table.sum().to_frame("TOTAL").T]))


def model_results_table():
    return pd.DataFrame(
        {
            "model": ["Mean baseline", "Linear regression", "Random forest", "Gradient boosting"],
            "feature_set": ["none", "A: BRD features", "A: BRD features", "A: BRD features"],
            "rmse": [0.20, 0.12, 0.11, 0.10]
        }
    )


def pr_curves():
    recall = np.linspace(0, 1, 30)

    return {
        "Gradient boosting": {"recall": recall, "precision": 0.95 - 0.5 * recall ** 2},
        "Logistic regression": {"recall": recall, "precision": 0.90 - 0.5 * recall ** 2}
    }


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
    "plot_margin_heatmap": lambda: viz.plot_margin_heatmap(margin_matrix()),
    "plot_mean_with_ci": lambda: viz.plot_mean_with_ci(
        segment_mean_table(), "mean_profit", "ci_low", "ci_high", median="median_profit",
        title="Profit per customer", ylabel="Profit"
    ),
    "plot_cluster_scatter": lambda: viz.plot_cluster_scatter(cluster_points(), explained_variance=(0.5, 0.3)),
    "plot_cluster_profile": lambda: viz.plot_cluster_profile(cluster_z_means()),
    "plot_monthly_series": lambda: viz.plot_monthly_series(monthly_table()),
    "plot_seasonal_index": lambda: viz.plot_seasonal_index(seasonal_table(), title="Sales"),
    "plot_trend_decomposition": lambda: viz.plot_trend_decomposition(decomposition_frame(), title="Sales", ylabel="Sales"),
    "plot_profit_change_effects": lambda: viz.plot_profit_change_effects(change_table(), title="By category"),
    "plot_model_comparison": lambda: viz.plot_model_comparison(model_results_table()),
    "plot_precision_recall_curves": lambda: viz.plot_precision_recall_curves(
        pr_curves(), operating_point=(0.7, 0.8), targets={"recall": 0.6, "precision": 0.6},
        prevalence=0.2, rule_point=(0.5, 0.7)
    ),
    "plot_precision_recall_curves (curves only)": lambda: viz.plot_precision_recall_curves(pr_curves()),
    "plot_count_heatmap": lambda: viz.plot_count_heatmap(mode_by_days(), title="Orders by ship mode and days to ship"),
    "plot_profit_by_discount_level": lambda: viz.plot_profit_by_discount_level(by_level_table()),
    "plot_low_vs_high_discount_margin": lambda: viz.plot_low_vs_high_discount_margin(low_vs_high_table(), high_from=0.3)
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


def test_discount_level_plot_colours_bars_by_sign():
    figure = viz.plot_profit_by_discount_level(by_level_table())

    bars = figure.axes[0].patches
    colours = [matplotlib.colors.to_hex(bar.get_facecolor()) for bar in bars]

    assert colours[:3] == [matplotlib.colors.to_hex("seagreen")] * 3
    assert colours[3:] == [matplotlib.colors.to_hex("firebrick")] * 2
    assert [tick.get_text() for tick in figure.axes[0].get_xticklabels()][0] == "0%"

    plt.close(figure)


def test_low_vs_high_plot_states_the_threshold_in_its_legend():
    figure = viz.plot_low_vs_high_discount_margin(low_vs_high_table(), high_from=0.3)

    legend = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]

    assert legend == ["Discount below 30%", "Discount 30% or more"]

    plt.close(figure)


def test_mean_plot_orders_groups_by_their_mean_and_labels_the_median():
    figure = viz.plot_mean_with_ci(
        segment_mean_table(), "mean_profit", "ci_low", "ci_high", median="median_profit"
    )

    labels = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]
    legend = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]

    assert labels == ["Consumer", "Corporate", "Home Office"]
    assert "median" in legend

    plt.close(figure)


def test_seasonal_plot_labels_months_by_name():
    figure = viz.plot_seasonal_index(seasonal_table())

    labels = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]

    assert labels[0] == "Jan" and labels[-1] == "Dec" and len(labels) == 12

    plt.close(figure)


def test_profit_change_plot_leaves_out_the_total_row():
    figure = viz.plot_profit_change_effects(change_table())

    labels = [tick.get_text() for tick in figure.axes[0].get_yticklabels()]

    assert "TOTAL" not in labels
    assert len(labels) == 3

    plt.close(figure)


def test_monthly_plot_has_four_panels_and_skips_the_average_for_short_series():
    figure = viz.plot_monthly_series(monthly_table().iloc[:8])

    assert len(figure.axes) == 4
    assert all(len(axis.get_lines()) >= 1 for axis in figure.axes)

    plt.close(figure)


def test_model_comparison_labels_models_with_their_feature_set():
    figure = viz.plot_model_comparison(model_results_table())

    labels = [tick.get_text() for tick in figure.axes[0].get_yticklabels()]

    assert labels[0] == "Mean baseline"
    assert labels[-1] == "Gradient boosting (A)"

    plt.close(figure)


def test_precision_recall_plot_marks_the_operating_point_and_targets():
    figure = viz.plot_precision_recall_curves(
        pr_curves(), operating_point=(0.7, 0.8), targets={"recall": 0.6, "precision": 0.6}, prevalence=0.2
    )

    legend = [text.get_text() for text in figure.axes[0].get_legend().get_texts()]

    assert "chosen threshold" in legend and "targets" in legend
    assert any(label.startswith("no skill") for label in legend)

    plt.close(figure)
