"""
visualisations.py

Reusable visualisation functions for the
Superstore Analytics project.
"""

import calendar
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Consistent styling across notebooks and dashboard
sns.set_theme(style="whitegrid")


# ==========================================================
# HELPERS
# ==========================================================

def _resolve_axes(ax, figsize):
    """
    Return (fig, ax) using a provided Axes
    or a newly created Figure/Axes pair.
    """

    if ax is None:
        return plt.subplots(figsize=figsize)

    return ax.figure, ax


def _quiet_heatmap(data, **kwargs):
    """
    seaborn.heatmap without one third-party warning.

    With a centred colour scale, seaborn 0.13 calls a Matplotlib method that
    newer Matplotlib versions flag for deprecation. The warning is about the
    libraries' own code, not about how the data is plotted, so it is
    silenced here, and only for this message.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The set_bad function will be deprecated")

        return sns.heatmap(data, **kwargs)


# ==========================================================
# CATEGORY VISUALISATIONS
# ==========================================================

def plot_category_profit_margin(
    category_summary,
    ax=None
):
    """
    Plot profit margin by category.
    """

    fig, ax = _resolve_axes(
        ax,
        figsize=(8, 5)
    )

    plot_data = (
        category_summary
        .sort_values(
            "profit_margin_pct",
            ascending=False
        )
        .reset_index()
    )

    sns.barplot(
        data=plot_data,
        x="category",
        y="profit_margin_pct",
        hue="category",
        palette="Blues_d",
        legend=False,
        ax=ax
    )

    ax.set_title(
        "Profit Margin by Category"
    )

    ax.set_xlabel(
        "Category"
    )

    ax.set_ylabel(
        "Profit Margin (%)"
    )

    fig.tight_layout()

    return fig


# ==========================================================
# SUBCATEGORY VISUALISATIONS
# ==========================================================

def plot_subcategory_profit_margin(
    subcategory_summary,
    ax=None
):
    """
    Plot profit margin by sub-category.
    """

    fig, ax = _resolve_axes(
        ax,
        figsize=(12, 8)
    )

    plot_data = (
        subcategory_summary
        .sort_values(
            "profit_margin_pct"
        )
        .reset_index()
    )

    sns.barplot(
        data=plot_data,
        x="profit_margin_pct",
        y="sub_category",
        hue="category",
        dodge=False,
        ax=ax
    )

    ax.axvline(
        x=0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_title(
        "Profit Margin by Sub-Category"
    )

    ax.set_xlabel(
        "Profit Margin (%)"
    )

    ax.set_ylabel(
        "Sub-Category"
    )

    fig.tight_layout()

    return fig


# ==========================================================
# DISCOUNT ANALYSIS
# ==========================================================

def plot_discount_band_profitability(
    discount_analysis,
    ax=None
):
    """
    Plot average profit by discount band.
    """

    fig, ax = _resolve_axes(
        ax,
        figsize=(10, 5)
    )

    plot_data = (
        discount_analysis
        .reset_index(drop=True)
    )

    sns.barplot(
        data=plot_data,
        x="discount_band",
        y="average_profit",
        hue="discount_band",
        palette="RdYlGn",
        legend=False,
        ax=ax
    )

    ax.axhline(
        y=0,
        color="black",
        linestyle="--",
        linewidth=1
    )

    ax.set_title(
        "Average Profit by Discount Band"
    )

    ax.set_xlabel(
        "Discount Band"
    )

    ax.set_ylabel(
        "Average Profit"
    )

    ax.tick_params(
        axis="x",
        rotation=20
    )

    fig.tight_layout()

    return fig


# ==========================================================
# REGIONAL ANALYSIS
# ==========================================================

def plot_regional_profit_margin(
    regional_performance,
    ax=None
):
    """
    Plot profit margin by region.
    """

    fig, ax = _resolve_axes(
        ax,
        figsize=(8, 5)
    )

    plot_data = (
        regional_performance
        .sort_values(
            "profit_margin_pct",
            ascending=False
        )
        .reset_index()
    )

    sns.barplot(
        data=plot_data,
        x="region",
        y="profit_margin_pct",
        hue="region",
        palette="Greens",
        legend=False,
        ax=ax
    )

    ax.set_title(
        "Profit Margin by Region"
    )

    ax.set_xlabel(
        "Region"
    )

    ax.set_ylabel(
        "Profit Margin (%)"
    )

    fig.tight_layout()

    return fig


def plot_sales_profit_by_region(
    regional_performance,
    metric="total_profit",
    ax=None
):
    """
    Plot regional sales or profit.

    Parameters
    ----------
    metric : str
        total_sales or total_profit
    """

    fig, ax = _resolve_axes(
        ax,
        figsize=(8, 5)
    )

    plot_data = (
        regional_performance
        .reset_index()
    )

    sns.barplot(
        data=plot_data,
        x="region",
        y=metric,
        hue="region",
        palette="Blues",
        legend=False,
        ax=ax
    )

    title_map = {
        "total_sales": "Sales by Region",
        "total_profit": "Profit by Region"
    }

    ax.set_title(
        title_map.get(
            metric,
            "Regional Performance"
        )
    )

    ax.set_xlabel(
        "Region"
    )

    ax.set_ylabel(
        metric.replace("_", " ").title()
    )

    fig.tight_layout()

    return fig


# ==========================================================
# CUSTOMER SEGMENTATION
# ==========================================================

def plot_customer_clusters(
    customer_df,
    ax=None
):
    """
    Plot K-Means customer segments.
    """

    fig, ax = _resolve_axes(
        ax,
        figsize=(10, 6)
    )

    sns.scatterplot(
        data=customer_df,
        x="total_sales",
        y="total_profit",
        hue="cluster",
        palette="Set2",
        ax=ax
    )

    ax.set_title(
        "Customer Segments"
    )

    ax.set_xlabel(
        "Total Sales"
    )

    ax.set_ylabel(
        "Total Profit"
    )

    fig.tight_layout()

    return fig


# ==========================================================
# CLASSIFICATION
# ==========================================================

def plot_confusion_matrix(
    cm,
    ax=None
):
    """
    Plot confusion matrix heatmap.
    """

    fig, ax = _resolve_axes(
        ax,
        figsize=(6, 5)
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )

    ax.set_title(
        "Confusion Matrix"
    )

    ax.set_xlabel(
        "Predicted"
    )

    ax.set_ylabel(
        "Actual"
    )

    fig.tight_layout()

    return fig

# ==========================================================
# GROUP COMPARISONS (used by several dashboard pages)
# ==========================================================

STATUS_COLOURS = {
    "Underperforming": "firebrick",
    "Outperforming": "seagreen",
    "In line with company": "grey",
    "Too few lines to judge": "lightgrey",
    "Too few customers to judge": "lightgrey",
    "Too few orders to judge": "lightgrey"
}


def plot_margin_with_ci(
    table,
    company_margin=None,
    horizontal=False,
    title="Profit Margin with 95% Interval",
    ax=None
):
    """
    Profit margin of each group with its 95% interval.

    ``table`` is indexed by group and needs profit_margin_pct, ci_low and
    ci_high. If it also has a ``status`` column (Underperforming,
    Outperforming, In line with company), points are coloured by it. The
    dashed line is the company margin when given.
    """
    count = len(table)

    fig, ax = _resolve_axes(
        ax,
        figsize=(9, max(4, 0.45 * count + 1.5)) if horizontal else (8, 5)
    )

    data = table.sort_values("profit_margin_pct", ascending=False)

    for position, (name, row) in enumerate(data.iterrows()):
        colour = STATUS_COLOURS.get(row.get("status"), "steelblue")

        has_interval = not (pd.isna(row["ci_low"]) or pd.isna(row["ci_high"]))

        low = row["profit_margin_pct"] - row["ci_low"] if has_interval else 0
        high = row["ci_high"] - row["profit_margin_pct"] if has_interval else 0

        if horizontal:
            ax.errorbar(
                row["profit_margin_pct"], position, xerr=[[low], [high]],
                fmt="o", capsize=4, color=colour
            )
        else:
            ax.errorbar(
                position, row["profit_margin_pct"], yerr=[[low], [high]],
                fmt="o", capsize=5, color=colour
            )

    labels = [str(name) for name in data.index]
    reference = None if company_margin is None else f"Company margin ({company_margin:.1f}%)"

    if horizontal:
        ax.set_yticks(range(count))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("Profit Margin (%)")

        if company_margin is not None:
            ax.axvline(company_margin, color="red", linestyle="--", linewidth=1, label=reference)

        ax.axvline(0, color="black", linewidth=1)
    else:
        ax.set_xticks(range(count))
        ax.set_xticklabels(labels, rotation=20 if count > 5 else 0)
        ax.set_ylabel("Profit Margin (%)")

        if company_margin is not None:
            ax.axhline(company_margin, color="red", linestyle="--", linewidth=1, label=reference)

        ax.axhline(0, color="black", linewidth=1)

    if company_margin is not None:
        ax.legend()

    ax.set_title(title)

    fig.tight_layout()

    return fig


def plot_sales_vs_profit_share(
    table,
    title="Share of Sales vs Share of Profit",
    ax=None
):
    """
    Side-by-side bars of each group's share of sales and share of profit.

    ``table`` is indexed by group and needs sales_share_pct and
    profit_share_pct. A group whose profit bar is much shorter than its
    sales bar sells a lot but earns little.
    """
    fig, ax = _resolve_axes(ax, figsize=(8, 5))

    index_name = table.index.name or "index"

    plot_data = (
        table[["sales_share_pct", "profit_share_pct"]]
        .rename(columns={"sales_share_pct": "Share of sales", "profit_share_pct": "Share of profit"})
        .reset_index()
        .melt(id_vars=index_name, var_name="measure", value_name="share")
    )

    sns.barplot(
        data=plot_data,
        x=index_name,
        y="share",
        hue="measure",
        ax=ax
    )

    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(index_name.replace("_", " ").title())
    ax.set_ylabel("Share (%)")
    ax.legend(title="")

    fig.tight_layout()

    return fig


def plot_margin_heatmap(
    matrix,
    title="Profit Margin (%)",
    ax=None
):
    """
    Heatmap of profit margin for a two-way table (for example region by
    category). Green is above zero, red below; blank cells had no sales.
    """
    fig, ax = _resolve_axes(
        ax,
        figsize=(max(6, 1.3 * matrix.shape[1] + 2), max(3.5, 0.6 * matrix.shape[0] + 1.5))
    )

    _quiet_heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        center=0,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel((matrix.columns.name or "").replace("_", " ").title())
    ax.set_ylabel((matrix.index.name or "").replace("_", " ").title())

    fig.tight_layout()

    return fig


# ==========================================================
# DISCOUNT VIEWS
# ==========================================================

def plot_profit_by_discount_level(
    by_level,
    title="Profit by Discount Level"
):
    """
    Total profit (bars, green above zero and red below) and margin (line)
    at each exact discount level.

    ``by_level`` is indexed by discount fraction and needs total_profit and
    profit_margin_pct (see analysis.profit_by_discount_level).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    labels = [f"{level:.0%}" for level in by_level.index]

    colours = [
        "seagreen" if value >= 0 else "firebrick"
        for value in by_level["total_profit"]
    ]

    axes[0].bar(labels, by_level["total_profit"], color=colours)
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_title("Total profit")
    axes[0].set_xlabel("Discount level")
    axes[0].set_ylabel("Total profit")

    axes[1].plot(labels, by_level["profit_margin_pct"], marker="o")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set_title("Profit margin")
    axes[1].set_xlabel("Discount level")
    axes[1].set_ylabel("Profit margin (%)")

    for ax in axes:
        ax.tick_params(axis="x", rotation=45 if len(labels) > 8 else 0)

    fig.suptitle(title)
    fig.tight_layout()

    return fig


def plot_low_vs_high_discount_margin(
    table,
    high_from,
    title=None,
    ax=None
):
    """
    Margin below and at/above a discount threshold for each group.

    ``table`` is indexed by group and needs margin_low_discount_pct and
    margin_high_discount_pct (see analysis.discount_profit_by_group).
    Groups with no lines on a side show no bar there.
    """
    count = len(table)

    fig, ax = _resolve_axes(ax, figsize=(10, max(4, 0.5 * count + 1.5)))

    low_label = f"Discount below {high_from:.0%}"
    high_label = f"Discount {high_from:.0%} or more"

    index_name = table.index.name or "index"

    plot_data = (
        table[["margin_low_discount_pct", "margin_high_discount_pct"]]
        .sort_values("margin_high_discount_pct", na_position="last")
        .rename(columns={"margin_low_discount_pct": low_label, "margin_high_discount_pct": high_label})
        .reset_index()
        .melt(id_vars=index_name, var_name="discount group", value_name="margin")
    )

    sns.barplot(
        data=plot_data,
        y=index_name,
        x="margin",
        hue="discount group",
        ax=ax
    )

    ax.axvline(0, color="black", linewidth=1)
    ax.set_title(title or "Margin below vs at/above the discount threshold")
    ax.set_xlabel("Profit margin (%)")
    ax.set_ylabel(index_name.replace("_", " ").title())
    ax.legend(title="")

    fig.tight_layout()

    return fig


# ==========================================================
# CUSTOMER VIEWS
# ==========================================================

def plot_mean_with_ci(
    table,
    estimate,
    ci_low,
    ci_high,
    median=None,
    title="Mean with 95% Interval",
    ylabel="Value",
    ax=None
):
    """
    A mean for each group with its 95% interval, and optionally a median
    marker (means of skewed values can be pulled by a few extreme cases).

    ``table`` is indexed by group; ``estimate``, ``ci_low``, ``ci_high`` and
    ``median`` name its columns. A group with a missing interval shows the
    point only.
    """
    fig, ax = _resolve_axes(ax, figsize=(8, 5))

    data = table.sort_values(estimate, ascending=False)

    for position, (name, row) in enumerate(data.iterrows()):
        has_interval = not (pd.isna(row[ci_low]) or pd.isna(row[ci_high]))

        low = row[estimate] - row[ci_low] if has_interval else 0
        high = row[ci_high] - row[estimate] if has_interval else 0

        ax.errorbar(
            position, row[estimate], yerr=[[low], [high]],
            fmt="o", capsize=5, color="steelblue",
            label="mean (95% interval)" if position == 0 else None
        )

        if median is not None:
            ax.scatter(
                position, row[median], marker="D", color="darkorange", zorder=3,
                label="median" if position == 0 else None
            )

    ax.set_xticks(range(len(data)))
    ax.set_xticklabels([str(name) for name in data.index])
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend()

    fig.tight_layout()

    return fig


def plot_cluster_scatter(
    points,
    explained_variance=None,
    title="Customers in the First Two Principal Components",
    ax=None
):
    """
    Customers plotted on two principal components, coloured by cluster.

    ``points`` needs PC1, PC2 and cluster_name. ``explained_variance`` is an
    optional pair of shares (0 to 1) for the axis labels.
    """
    fig, ax = _resolve_axes(ax, figsize=(8, 6))

    sns.scatterplot(
        data=points, x="PC1", y="PC2", hue="cluster_name",
        palette="Set2", alpha=0.8, ax=ax
    )

    if explained_variance is not None:
        ax.set_xlabel(f"PC1 ({explained_variance[0] * 100:.0f}%)")
        ax.set_ylabel(f"PC2 ({explained_variance[1] * 100:.0f}%)")

    ax.set_title(title)
    ax.legend(title="")

    fig.tight_layout()

    return fig


def plot_cluster_profile(
    z_means,
    title="Cluster Means in Standardised Units (0 = Average Customer)",
    ax=None
):
    """
    Heatmap of each cluster's average on the clustering features, in
    standardised units. For recency a positive value means a longer time
    since the last order.
    """
    fig, ax = _resolve_axes(
        ax,
        figsize=(max(6, 1.4 * z_means.shape[1] + 2), max(3, 0.7 * z_means.shape[0] + 1.5))
    )

    _quiet_heatmap(z_means, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)

    ax.set_title(title)
    ax.set_ylabel("")

    fig.tight_layout()

    return fig


# ==========================================================
# SHIPPING VIEWS
# ==========================================================

def plot_count_heatmap(
    table,
    title="Orders",
    ax=None
):
    """
    Heatmap of counts for a two-way table (for example orders by ship mode
    and days to ship). Darker cells have more orders.
    """
    fig, ax = _resolve_axes(
        ax,
        figsize=(max(6, 0.9 * table.shape[1] + 3), max(3, 0.6 * table.shape[0] + 1.5))
    )

    sns.heatmap(table, annot=True, fmt="d", cmap="Blues", ax=ax)

    ax.set_title(title)
    ax.set_xlabel((table.columns.name or "").replace("_", " ").title())
    ax.set_ylabel((table.index.name or "").replace("_", " ").title())

    fig.tight_layout()

    return fig


# ==========================================================
# TREND VIEWS
# ==========================================================

def plot_monthly_series(monthly, title="Monthly Trends"):
    """
    Four panels (orders, sales, profit, margin) over the months, each with
    a 12-month rolling average drawn over the noisier monthly line.

    ``monthly`` is indexed by month and needs orders, sales, profit and
    profit_margin_pct (see analysis.monthly_summary).
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)

    panels = [
        ("orders", "Orders"),
        ("sales", "Sales"),
        ("profit", "Profit"),
        ("profit_margin_pct", "Profit margin (%)")
    ]

    for ax, (column, label) in zip(axes.ravel(), panels):
        ax.plot(monthly.index, monthly[column], marker="o", markersize=3, alpha=0.6, label="monthly")

        rolling = monthly[column].rolling(12).mean()

        if rolling.notna().any():
            ax.plot(monthly.index, rolling, color="red", linewidth=2, label="12-month average")

        if column in ("profit", "profit_margin_pct"):
            ax.axhline(0, color="black", linewidth=1)

        ax.set_title(label)

    axes[0, 0].legend()

    for ax in axes[1]:
        ax.set_xlabel("Order month")

    fig.suptitle(title)
    fig.tight_layout()

    return fig


def plot_seasonal_index(index_table, title="Seasonal Index", ax=None):
    """
    Seasonal index by calendar month (100 = an average month of the year),
    with the range across years as a band.

    ``index_table`` is indexed by month number 1 to 12 and needs index, min
    and max (see analysis.seasonal_index).
    """
    fig, ax = _resolve_axes(ax, figsize=(8, 4.8))

    labels = [calendar.month_abbr[int(month)] for month in index_table.index]

    ax.fill_between(labels, index_table["min"], index_table["max"], alpha=0.2, label="range across years")
    ax.plot(labels, index_table["index"], marker="o", color="steelblue", label="average")
    ax.axhline(100, color="red", linestyle="--", linewidth=1)

    ax.set_title(title)
    ax.set_xlabel("Calendar month")
    ax.set_ylabel("Index (100 = average month)")
    ax.legend()

    fig.tight_layout()

    return fig


def plot_trend_decomposition(frame, title="Trend and Seasonality", ylabel="Value", ax=None):
    """
    Observed series, seasonally adjusted series and trend on one chart.

    ``frame`` comes from analysis.decompose_monthly.
    """
    fig, ax = _resolve_axes(ax, figsize=(10, 4.8))

    ax.plot(frame.index, frame["observed"], color="grey", alpha=0.5, label="observed")
    ax.plot(frame.index, frame["seasonally_adjusted"], color="steelblue", label="seasonally adjusted")
    ax.plot(frame.index, frame["trend"], color="red", linewidth=2, label="trend")

    ax.set_title(title)
    ax.set_xlabel("Order month")
    ax.set_ylabel(ylabel)
    ax.legend()

    fig.tight_layout()

    return fig


def plot_profit_change_effects(table, title="Change in Profit", ax=None):
    """
    Each group's change in profit split into a sales effect and a margin
    effect. ``table`` comes from analysis.profit_change_decomposition; a
    TOTAL row, if present, is left out of the chart.
    """
    body = table.drop(index="TOTAL", errors="ignore")

    fig, ax = _resolve_axes(ax, figsize=(8, max(3.5, 0.5 * len(body) + 1.5)))

    body[["sales_effect", "margin_effect"]].rename(
        columns={"sales_effect": "Sales effect", "margin_effect": "Margin effect"}
    ).plot.barh(ax=ax, color=["steelblue", "darkorange"])

    ax.axvline(0, color="black", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Change in profit")
    ax.set_ylabel("")

    fig.tight_layout()

    return fig


# ==========================================================
# MODEL VIEWS
# ==========================================================

def plot_model_comparison(results, metric="rmse", title="Test-Period Error by Model"):
    """
    Bar chart of an error metric for each model and feature set.

    ``results`` is a DataFrame with model, feature_set and the metric
    column. Lower is better for rmse and mae.
    """
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.55 * len(results) + 1.5)))

    labels = [
        model if set_name == "none" else f"{model} ({set_name[0]})"
        for model, set_name in zip(results["model"], results["feature_set"])
    ]

    colours = {
        "Mean baseline": "grey",
        "Linear regression": "steelblue",
        "Random forest": "seagreen",
        "Gradient boosting": "darkorange"
    }

    ax.barh(labels, results[metric], color=[colours.get(model, "steelblue") for model in results["model"]])
    ax.invert_yaxis()

    ax.set_title(title)
    ax.set_xlabel(metric.upper())

    fig.tight_layout()

    return fig


def plot_precision_recall_curves(
    curves,
    operating_point=None,
    targets=None,
    prevalence=None,
    rule_point=None,
    title="Precision-Recall for the Loss Class"
):
    """
    Precision-recall curves for the loss class.

    ``curves`` maps a label to a dict with precision and recall lists.
    ``operating_point`` is a (recall, precision) pair for the chosen
    threshold, ``rule_point`` the same for a simple rule, ``targets`` a dict
    with recall and precision (drawn as dashed lines) and ``prevalence`` the
    share of losses (the no-skill level).
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for label, curve in curves.items():
        ax.plot(curve["recall"], curve["precision"], label=label)

    if prevalence is not None:
        ax.axhline(prevalence, color="grey", linestyle=":", label=f"no skill ({prevalence:.2f})")

    if targets is not None:
        ax.axhline(targets["precision"], color="red", linestyle="--", linewidth=1)
        ax.axvline(targets["recall"], color="red", linestyle="--", linewidth=1, label="targets")

    if rule_point is not None:
        ax.scatter(*rule_point, color="black", zorder=3, label="discount rule")

    if operating_point is not None:
        ax.scatter(*operating_point, color="red", s=70, zorder=4, label="chosen threshold")

    ax.set_title(title)
    ax.set_xlabel("Recall (share of losses caught)")
    ax.set_ylabel("Precision (share of flags that are real losses)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend()

    fig.tight_layout()

    return fig
