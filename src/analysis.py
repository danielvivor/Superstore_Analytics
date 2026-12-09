"""
analysis.py

Reusable business-analysis functions. Provides functionality for:

- Dataset overview and descriptive statistics (EDA)
- Outlier detection and correlation analysis (EDA)
- Grouped performance summaries
- Profitability Analysis
- Discount Analysis
- Operational Analysis
- Customer Segmentation preparation

Definitions follow the Business Requirements Document (v2), section 4:
a row is an ORDER LINE, an ORDER is a distinct order_id, and profit margin
is sum(profit) / sum(sales), never an average of line-level margins.
"""

import pandas as pd

NUMERIC_COLS = [
    "sales",
    "profit",
    "quantity",
    "discount",
    "days_to_ship"
]


# .....................................
# Core metrics
# .....................................

def profit_margin(df):
    """
    Profit margin as a percentage: sum(profit) / sum(sales) * 100.

    Returns NaN when total sales are zero.
    """
    total_sales = df["sales"].sum()

    if total_sales == 0:
        return float("nan")

    return df["profit"].sum() / total_sales * 100


def summarise_by(df, column):
    """
    Sales, profit, margin and loss-making share for each value of a column.

    Parameters
    ----------
    column : str
        Any categorical column, e.g. 'region', 'category', 'segment'.

    Returns
    -------
    pd.DataFrame
        Indexed by the column's values, sorted by total_profit (descending).
        profit_margin_pct is sum(profit) / sum(sales) per group.
        loss_making_share_pct is the percentage of order lines with
        profit < 0.
    """
    summary = (
        df.groupby(column)
        .agg(
            total_sales=("sales", "sum"),
            total_profit=("profit", "sum"),
            order_lines=("sales", "size"),
            loss_making_lines=("profit", lambda s: (s < 0).sum())
        )
    )

    summary["profit_margin_pct"] = (
        summary["total_profit"] / summary["total_sales"] * 100
    )

    summary["loss_making_share_pct"] = (
        summary["loss_making_lines"] / summary["order_lines"] * 100
    )

    return (
        summary
        .drop(columns="loss_making_lines")
        .sort_values("total_profit", ascending=False)
    )


# .....................................
# Dataset overview
# .....................................

def dataset_overview(df):
    """
    High-level facts about the dataset: size, unit of analysis,
    date range and the number of distinct entities.

    Returns
    -------
    pd.DataFrame
        Two columns: metric, value.
    """
    product_col = "product_id" if "product_id" in df.columns else "product_name"

    order_start = df["order_date"].min()
    order_end = df["order_date"].max()

    loss_lines = int((df["profit"] < 0).sum())
    zero_lines = int((df["profit"] == 0).sum())

    rows = [
        ("Order lines (rows)", f"{len(df):,}"),
        ("Orders (distinct order_id)", f"{df['order_id'].nunique():,}"),
        (
            "Average lines per order",
            f"{len(df) / df['order_id'].nunique():.2f}"
        ),
        ("Customers", f"{df['customer_id'].nunique():,}"),
        ("Products", f"{df[product_col].nunique():,}"),
        ("First order date", order_start.date().isoformat()),
        ("Last order date", order_end.date().isoformat()),
        ("Span (days)", f"{(order_end - order_start).days:,}"),
        ("Regions", f"{df['region'].nunique()}"),
        ("Categories", f"{df['category'].nunique()}"),
        ("Sub-categories", f"{df['sub_category'].nunique()}"),
        ("Ship modes", f"{df['ship_mode'].nunique()}"),
        (
            "Loss-making lines (profit < 0)",
            f"{loss_lines:,} ({loss_lines / len(df):.1%})"
        ),
        ("Zero-profit lines", f"{zero_lines:,}"),
    ]

    return pd.DataFrame(rows, columns=["metric", "value"])


# .....................................
# Descriptive statistics and outliers
# .....................................

def descriptive_statistics(df, columns=None):
    """
    Numerical summary statistics, one row per variable.

    Adds skewness, excess kurtosis and the number of missing values to the
    usual pandas describe() output.
    """
    columns = columns or NUMERIC_COLS

    summary = df[columns].describe().T

    summary["skewness"] = df[columns].skew()
    summary["kurtosis"] = df[columns].kurt()
    summary["missing"] = df[columns].isna().sum()

    return summary.round(3)


def outlier_summary(df, columns=None, k=1.5):
    """
    Count outliers per column using the IQR rule.

    A value is an outlier if it lies below Q1 - k*IQR or above Q3 + k*IQR.
    Outliers are only counted, never removed.

    Parameters
    ----------
    k : float
        Fence multiplier (1.5 is the conventional choice).
    """
    columns = columns or NUMERIC_COLS

    rows = []

    for col in columns:
        series = df[col].dropna()

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - k * iqr
        upper = q3 + k * iqr

        n_low = int((series < lower).sum())
        n_high = int((series > upper).sum())

        rows.append(
            {
                "column": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_fence": lower,
                "upper_fence": upper,
                "low_outliers": n_low,
                "high_outliers": n_high,
                "outliers": n_low + n_high,
                "outlier_pct": (n_low + n_high) / len(series) * 100
            }
        )

    return pd.DataFrame(rows).set_index("column").round(3)


# .....................................
# Correlation Analysis
# .....................................

def correlation_matrix(
    df,
    method="pearson",
    columns=None
):
    """
    Generate a correlation matrix.

    Parameters
    ----------
    method : str
        'pearson' or 'spearman'
    columns : list, optional
        Defaults to the numeric analysis columns.
    """
    columns = columns or NUMERIC_COLS

    return (
        df[columns]
        .corr(method=method)
        .round(3)
    )


def correlation_comparison(df, columns=None):
    """
    Pearson and Spearman correlations side by side for every pair
    of variables, sorted by the strength of the Spearman correlation.

    A large gap between the two usually points to skew, outliers or a
    non-linear (but monotonic) relationship.
    """
    columns = columns or NUMERIC_COLS

    pearson = df[columns].corr(method="pearson")
    spearman = df[columns].corr(method="spearman")

    rows = []

    for i, first in enumerate(columns):
        for second in columns[i + 1:]:
            rows.append(
                {
                    "variable_1": first,
                    "variable_2": second,
                    "pearson": pearson.loc[first, second],
                    "spearman": spearman.loc[first, second],
                }
            )

    result = pd.DataFrame(rows)

    result["abs_difference"] = (
        result["pearson"] - result["spearman"]
    ).abs()

    return (
        result
        .sort_values("spearman", key=lambda s: s.abs(), ascending=False)
        .round(3)
        .reset_index(drop=True)
    )


# .....................................
# Profitability Analysis
# .....................................

def loss_making_lines(df):
    """
    Return all order lines with negative profit (profit < 0).
    """
    return df[df["profit"] < 0]


def loss_making_orders(df):
    """
    Return all order lines with negative profit.

    Kept for backwards compatibility. These are order LINES, not orders;
    prefer ``loss_making_lines``.
    """
    return loss_making_lines(df)


def top_loss_making_products(df, top_n=100):
    """
    Identify products generating the biggest losses.
    """

    return (
        df.groupby(
            ["category", "sub_category", "product_name"]
        )
        .agg(
            total_sales=("sales", "sum"),
            total_loss=("profit", "sum")
        )
        .sort_values(
            by="total_loss",
            ascending=True
        )
        .head(top_n)
        .reset_index()
    )


def top_profit_making_products(df, top_n=100):
    """
    Identify products generating the biggest profits.
    """

    return (
        df.groupby(
            ["category", "sub_category", "product_name"]
        )
        .agg(
            total_sales=("sales", "sum"),
            total_profit=("profit", "sum")
        )
        .sort_values(
            by="total_profit",
            ascending=False
        )
        .head(top_n)
        .reset_index()
    )


# ...............................
# Discount Analysis
# ...............................

def inspect_discount_intervals(
    df,
    column="discount",
    print_output=True
):
    """
    Inspect available discount values and distributions.
    """

    series = df[column].dropna()

    results = {
        "unique_values": sorted(series.unique()),
        "summary_stats": series.describe(),
        "value_counts": series.value_counts().sort_index()
    }

    if print_output:
        print("Unique Discounts:")
        print(results["unique_values"])

        print("\nSummary Statistics:")
        print(results["summary_stats"])

        print("\nDiscount Counts:")
        print(results["value_counts"])

    return results


def analyze_discount_bands(df):
    """
    Create business-friendly discount tiers and
    summarise profitability by discount level.
    """

    bins = [
        -0.001,
        0.00,
        0.20,
        0.32,
        0.50,
        1.00
    ]

    labels = [
        "0% (No Discount)",
        "1-20% (Low)",
        "21-32% (Moderate)",
        "33-50% (High)",
        ">50% (Aggressive)"
    ]

    temp = df.copy()

    temp["discount_band"] = pd.cut(
        temp["discount"],
        bins=bins,
        labels=labels
    )

    return (
        temp.groupby(
            "discount_band",
            observed=False
        )
        .agg(
            total_sales=("sales", "sum"),
            average_sales=("sales", "mean"),
            total_profit=("profit", "sum"),
            average_profit=("profit", "mean"),
            order_count=("order_id", "nunique")
        )
        .reset_index()
    )


def find_profitability_threshold(df):
    """
    Find the lowest discount level where total profit
    at that discount tier becomes negative.

    NOTE: to be revised in Notebook 02 to match the BRD definition
    (negative at this level AND at every higher level).
    """

    summary = (
        df.groupby("discount")["profit"]
        .sum()
        .reset_index()
    )

    loss_thresholds = summary.loc[
        summary["profit"] < 0,
        "discount"
    ]

    if not loss_thresholds.empty:
        return loss_thresholds.min()

    return None


def high_discount_losses(
    df,
    discount_threshold=0.30
):
    """
    Identify products receiving high discounts
    while generating losses.
    """

    losses = df[
        (df["discount"] >= discount_threshold)
        &
        (df["profit"] < 0)
    ]

    return (
        losses.groupby(
            [
                "category",
                "sub_category",
                "product_name"
            ]
        )
        .agg(
            total_loss=("profit", "sum"),
            total_sales=("sales", "sum"),
            avg_discount=("discount", "mean")
        )
        .sort_values(
            by="total_loss"
        )
        .reset_index()
    )


# ..........................
# Operational Analysis
# ..........................

def shipping_performance(df):
    """
    Shipping duration summary statistics.
    """

    return {
        "average_days_to_ship":
            round(df["days_to_ship"].mean(), 2),

        "maximum_days_to_ship":
            df["days_to_ship"].max(),

        "minimum_days_to_ship":
            df["days_to_ship"].min()
    }


# ................................
# Statistical testing preparation
# ................................

def regional_profit_groups(df):
    """
    Return profit grouped by region.

    Useful for:
    - ANOVA
    - Kruskal-Wallis
    """

    return {
        region: group["profit"]
        for region, group
        in df.groupby("region")
    }


# .....................................
# Customer Segment preparation
# .....................................

def customer_metrics(df):
    """
    Aggregate customer-level metrics.

    Useful for:
    - K-Means Clustering
    - Customer Segmentation

    NOTE: to be extended with recency (RFM) in Notebook 08.
    """

    return (
        df.groupby("customer_id")
        .agg(
            total_sales=("sales", "sum"),
            total_profit=("profit", "sum"),
            order_count=("order_id", "nunique"),
            total_quantity=("quantity", "sum")
        )
        .reset_index()
    )