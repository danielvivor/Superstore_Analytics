"""
visualisations.py

Reusable visualisation functions for the
Superstore Analytics project.
"""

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
    "Too few lines to judge": "lightgrey"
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

    # Seaborn 0.13 calls a Matplotlib method that newer Matplotlib versions
    # flag for deprecation when cells are blank (no sales). The warning is
    # about the libraries' own code, so it is silenced here, and only here.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The set_bad function will be deprecated")

        sns.heatmap(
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
