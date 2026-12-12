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


DISCOUNT_BINS = [-0.001, 0.00, 0.20, 0.32, 0.50, 1.00]

DISCOUNT_LABELS = [
    "0% (No Discount)",
    "1-20% (Low)",
    "21-32% (Moderate)",
    "33-50% (High)",
    ">50% (Aggressive)"
]


def analyze_discount_bands(df):
    """
    Create business-friendly discount tiers and
    summarise profitability by discount band.

    Besides totals and averages, reports the median profit (robust to the
    heavy skew in profit), the band margin (sum(profit) / sum(sales)) and
    the share of order lines that lose money.
    """

    temp = df.copy()

    temp["discount_band"] = pd.cut(
        temp["discount"],
        bins=DISCOUNT_BINS,
        labels=DISCOUNT_LABELS
    )

    table = (
        temp.groupby(
            "discount_band",
            observed=False
        )
        .agg(
            order_lines=("profit", "size"),
            order_count=("order_id", "nunique"),
            total_sales=("sales", "sum"),
            average_sales=("sales", "mean"),
            total_profit=("profit", "sum"),
            average_profit=("profit", "mean"),
            median_profit=("profit", "median"),
            loss_lines=("profit", lambda s: (s < 0).sum())
        )
        .reset_index()
    )

    table["profit_margin_pct"] = (
        table["total_profit"] / table["total_sales"] * 100
    )

    table["loss_making_share_pct"] = (
        table["loss_lines"] / table["order_lines"] * 100
    )

    return table.drop(columns="loss_lines")


def profit_by_discount_level(df):
    """
    Profitability at each exact discount value found in the data.

    Returns one row per discount level (ascending), with order lines,
    totals, average and median profit, margin (sum(profit) / sum(sales)),
    the share of loss-making lines, and average sales and quantity per line.
    """

    table = (
        df.groupby("discount")
        .agg(
            order_lines=("profit", "size"),
            total_sales=("sales", "sum"),
            total_profit=("profit", "sum"),
            average_profit=("profit", "mean"),
            median_profit=("profit", "median"),
            average_sales=("sales", "mean"),
            average_quantity=("quantity", "mean"),
            loss_lines=("profit", lambda s: (s < 0).sum())
        )
    )

    table["profit_margin_pct"] = (
        table["total_profit"] / table["total_sales"] * 100
    )

    table["loss_making_share_pct"] = (
        table["loss_lines"] / table["order_lines"] * 100
    )

    return table.drop(columns="loss_lines")


def _first_persistent_negative(totals):
    """
    Given total profit per level (any order), return the lowest level from
    which total profit is negative at that level AND at every higher level.
    Returns None if the highest level is not negative.
    """

    totals = totals.sort_index()

    start = None

    for level in reversed(list(totals.index)):
        if totals[level] < 0:
            start = level
        else:
            break

    return start


def discount_threshold(df):
    """
    Profitability deterioration threshold (BRD definition): the lowest
    discount level at which total profit is negative and stays negative
    at all higher levels.

    Returns
    -------
    dict with keys
        threshold_level : float or None
        last_level_before : the highest discount level below the threshold
            (the last level that was not part of the persistent losses)
        isolated_negative_levels : levels below the threshold whose total
            profit is negative but which are followed by recovery
        threshold_band : the same idea applied to the discount bands
    """

    level_totals = df.groupby("discount")["profit"].sum().sort_index()

    threshold = _first_persistent_negative(level_totals)

    if threshold is None:
        last_before = None
        isolated = []
    else:
        below = level_totals[level_totals.index < threshold]
        last_before = below.index.max() if len(below) else None
        isolated = below[below < 0].index.tolist()

    band_totals = (
        analyze_discount_bands(df)
        .set_index("discount_band")["total_profit"]
    )

    return {
        "threshold_level": (float(threshold) if threshold is not None else None),
        "last_level_before": (float(last_before) if last_before is not None else None),
        "isolated_negative_levels": isolated,
        "threshold_band": _first_persistent_negative(band_totals)
    }


def find_profitability_threshold(df):
    """
    Lowest discount level at which total profit is negative and stays
    negative at all higher levels (BRD definition). None if there is none.
    """

    return discount_threshold(df)["threshold_level"]


def correlation_with_ci(
    x,
    y,
    method="spearman",
    confidence=0.95
):
    """
    Correlation with p-value, confidence interval and an effect-size label.

    Parameters
    ----------
    method : str
        'spearman' (default, robust to skew) or 'pearson'.

    Returns
    -------
    dict with coefficient, p_value, ci_low, ci_high, n, effect_size.
    The interval uses the Fisher z-transform; for Spearman the standard
    error is 1.06 / sqrt(n - 3) (Fieller, Hartley and Pearson).
    effect_size labels |r| as negligible (<0.1), small (<0.3),
    medium (<0.5) or large.
    """
    import numpy as np
    from scipy import stats

    data = pd.concat([x, y], axis=1).dropna()
    n = len(data)

    empty = {
        "coefficient": float("nan"),
        "p_value": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "n": n,
        "effect_size": "n/a"
    }

    first, second = data.iloc[:, 0], data.iloc[:, 1]

    if n < 4 or first.nunique() < 2 or second.nunique() < 2:
        return empty

    if method == "spearman":
        r, p = stats.spearmanr(first, second)
        se = 1.06 / np.sqrt(n - 3)
    elif method == "pearson":
        r, p = stats.pearsonr(first, second)
        se = 1.0 / np.sqrt(n - 3)
    else:
        raise ValueError("method must be 'spearman' or 'pearson'")

    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    critical = stats.norm.ppf(0.5 + confidence / 2)

    strength = abs(r)

    if strength < 0.1:
        label = "negligible"
    elif strength < 0.3:
        label = "small"
    elif strength < 0.5:
        label = "medium"
    else:
        label = "large"

    return {
        "coefficient": float(r),
        "p_value": float(p),
        "ci_low": float(np.tanh(z - critical * se)),
        "ci_high": float(np.tanh(z + critical * se)),
        "n": n,
        "effect_size": label
    }


def discount_profit_by_group(
    df,
    group="sub_category",
    high_discount_from=0.30
):
    """
    Compare low- and high-discount performance within each group.

    Lines with discount >= high_discount_from count as high-discount.
    Showing the split inside each group (e.g. sub-category) separates the
    discount effect from product mix.

    Returns one row per group, sorted by profit from high-discount lines
    (largest loss first), with the within-group Spearman correlation
    between discount and profit.
    """

    rows = []

    for name, part in df.groupby(group):

        high = part[part["discount"] >= high_discount_from]
        low = part[part["discount"] < high_discount_from]

        rows.append(
            {
                group: name,
                "order_lines": len(part),
                "average_discount": part["discount"].mean(),
                "high_discount_share_pct": len(high) / len(part) * 100,
                "profit_low_discount": low["profit"].sum(),
                "profit_high_discount": high["profit"].sum(),
                "margin_low_discount_pct": profit_margin(low),
                "margin_high_discount_pct": profit_margin(high),
                "spearman_discount_profit": correlation_with_ci(
                    part["discount"], part["profit"]
                )["coefficient"]
            }
        )

    return (
        pd.DataFrame(rows)
        .set_index(group)
        .sort_values("profit_high_discount")
    )


def high_discount_losses(
    df,
    discount_threshold=0.30
):
    """
    Identify products receiving high discounts
    while generating losses.

    Only order lines with discount >= discount_threshold AND profit < 0
    are counted. This is a view of where high-discount losses sit, not the
    BRD's "consistently loss-making product" list (see Notebook 04).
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
