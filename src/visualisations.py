"""
visualisations.py

Reusable visualisation functions for the
Superstore Analytics project.
"""

import matplotlib.pyplot as plt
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