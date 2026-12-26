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

import numpy as np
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


# .....................................
# Group comparison (regions, segments, ...)
# .....................................

def bootstrap_margin_ci(
    df,
    group,
    n_boot=1000,
    confidence=0.95,
    seed=42
):
    """
    Bootstrap confidence interval for profit margin within each group.

    Order lines are resampled with replacement inside each group and the
    margin sum(profit) / sum(sales) * 100 is recomputed each time. This
    treats lines as independent, so intervals are somewhat optimistic.

    Returns one row per group with margin_pct, ci_low, ci_high and n.
    """
    rng = np.random.default_rng(seed)

    lower = (1 - confidence) / 2 * 100
    upper = (1 + confidence) / 2 * 100

    rows = []

    for name, part in df.groupby(group):

        sales = part["sales"].to_numpy()
        profit = part["profit"].to_numpy()
        n = len(part)

        picks = rng.integers(0, n, size=(n_boot, n))

        margins = profit[picks].sum(axis=1) / sales[picks].sum(axis=1) * 100
        low, high = np.percentile(margins, [lower, upper])

        rows.append(
            {
                group: name,
                "n": n,
                "margin_pct": profit.sum() / sales.sum() * 100,
                "ci_low": low,
                "ci_high": high
            }
        )

    return pd.DataFrame(rows).set_index(group)


def kruskal_effect(df, group, value="profit"):
    """
    Kruskal-Wallis test with an effect size.

    Compares the distribution of ``value`` across the groups in ``group``.
    Effect size is epsilon-squared, H / (n - 1), labelled with the common
    conventions: <0.01 negligible, <0.06 small, <0.14 medium, else large.

    Returns a dict: statistic, p_value, n, groups, epsilon_squared,
    effect_size.
    """
    from scipy import stats

    samples = [
        part[value].dropna().to_numpy()
        for _, part in df.groupby(group)
    ]

    statistic, p_value = stats.kruskal(*samples)

    n = sum(len(sample) for sample in samples)
    epsilon_squared = statistic / (n - 1)

    if epsilon_squared < 0.01:
        label = "negligible"
    elif epsilon_squared < 0.06:
        label = "small"
    elif epsilon_squared < 0.14:
        label = "medium"
    else:
        label = "large"

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "n": n,
        "groups": len(samples),
        "epsilon_squared": float(epsilon_squared),
        "effect_size": label
    }


def dunn_posthoc(
    df,
    group,
    value="profit",
    adjust="holm"
):
    """
    Dunn's post-hoc test after a Kruskal-Wallis test, with tie correction.

    Every pair of groups is compared on mean rank. A positive z means
    group_1 has higher values (higher mean rank) than group_2.

    Parameters
    ----------
    adjust : {'holm', 'bonferroni', 'none'}
        Multiple-comparison correction applied to the p-values.

    Returns
    -------
    pd.DataFrame with group_1, group_2, mean_rank_diff, z, p_value,
    p_adjusted and significant (p_adjusted < 0.05).
    """
    from scipy import stats

    data = df[[group, value]].dropna().copy()
    data["rank"] = stats.rankdata(data[value])

    total = len(data)

    _, tie_counts = np.unique(data[value], return_counts=True)
    tie_term = (tie_counts ** 3 - tie_counts).sum()

    variance = total * (total + 1) / 12 - tie_term / (12 * (total - 1))

    mean_rank = data.groupby(group)["rank"].mean()
    sizes = data.groupby(group).size()

    names = list(mean_rank.index)

    rows = []

    for i, first in enumerate(names):
        for second in names[i + 1:]:

            diff = mean_rank[first] - mean_rank[second]
            se = np.sqrt(variance * (1 / sizes[first] + 1 / sizes[second]))
            z = diff / se

            rows.append(
                {
                    "group_1": first,
                    "group_2": second,
                    "mean_rank_diff": diff,
                    "z": z,
                    "p_value": 2 * stats.norm.sf(abs(z))
                }
            )

    result = pd.DataFrame(rows)

    p = result["p_value"].to_numpy()
    m = len(p)

    if adjust == "holm":
        adjusted = np.empty(m)
        running = 0.0

        for position, index in enumerate(np.argsort(p)):
            running = max(running, (m - position) * p[index])
            adjusted[index] = min(1.0, running)

    elif adjust == "bonferroni":
        adjusted = np.minimum(1.0, p * m)

    elif adjust == "none":
        adjusted = p

    else:
        raise ValueError("adjust must be 'holm', 'bonferroni' or 'none'")

    result["p_adjusted"] = adjusted
    result["significant"] = result["p_adjusted"] < 0.05

    return result


def mix_rate_decomposition(df, group="region", mix="category"):
    """
    Split each group's margin gap versus the company into a MIX effect and
    a RATE effect.

    - margin_at_company_mix: the margin the group would earn if its sales
      were spread across ``mix`` values exactly like the company's, keeping
      its own margin within each value.
    - mix_effect_pp = actual margin - margin_at_company_mix
      (gap explained by selling a different product mix)
    - rate_effect_pp = margin_at_company_mix - company margin
      (gap explained by earning more or less within the same products)
    - gap_pp = mix_effect_pp + rate_effect_pp = actual - company margin

    Where a group sells nothing in a ``mix`` value, the company margin for
    that value is used.
    """
    sales = df.pivot_table(
        index=group, columns=mix, values="sales",
        aggfunc="sum", fill_value=0
    )
    profit = df.pivot_table(
        index=group, columns=mix, values="profit",
        aggfunc="sum", fill_value=0
    )

    company_sales = sales.sum()
    company_profit = profit.sum()

    weights = company_sales / company_sales.sum()
    company_mix_margin = company_profit / company_sales
    company_margin = company_profit.sum() / company_sales.sum()

    group_margin = profit.div(sales.where(sales > 0))
    group_margin = group_margin.apply(
        lambda column: column.fillna(company_mix_margin[column.name])
    )

    actual = profit.sum(axis=1) / sales.sum(axis=1)
    at_company_mix = (group_margin * weights).sum(axis=1)

    result = pd.DataFrame(
        {
            "margin_pct": actual * 100,
            "margin_at_company_mix_pct": at_company_mix * 100,
            "mix_effect_pp": (actual - at_company_mix) * 100,
            "rate_effect_pp": (at_company_mix - company_margin) * 100,
            "gap_pp": (actual - company_margin) * 100
        }
    )

    return result.sort_values("gap_pp")


def _holm_adjust(p_values):
    """Holm-adjusted p-values for an array-like of raw p-values."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0

    for position, index in enumerate(np.argsort(p)):
        running = max(running, (m - position) * p[index])
        adjusted[index] = min(1.0, running)

    return adjusted


holm_adjust = _holm_adjust


def bootstrap_mean_ci(
    df,
    group,
    column,
    n_boot=1000,
    confidence=0.95,
    seed=42
):
    """
    Bootstrap confidence interval for the mean of ``column`` within each
    group. Rows are resampled with replacement inside each group, so pass a
    table at the level you want to resample (e.g. one row per customer).

    Returns one row per group with n, mean, median, ci_low, ci_high.
    """
    rng = np.random.default_rng(seed)

    lower = (1 - confidence) / 2 * 100
    upper = (1 + confidence) / 2 * 100

    rows = []

    for name, part in df.groupby(group):

        values = part[column].to_numpy()
        n = len(values)

        picks = rng.integers(0, n, size=(n_boot, n))
        means = values[picks].mean(axis=1)

        low, high = np.percentile(means, [lower, upper])

        rows.append(
            {
                group: name,
                "n": n,
                "mean": values.mean(),
                "median": float(np.median(values)),
                "ci_low": low,
                "ci_high": high
            }
        )

    return pd.DataFrame(rows).set_index(group)


def compare_group_correlations(
    df,
    group,
    x,
    y,
    method="spearman"
):
    """
    Do groups differ in the strength of the x-y correlation?

    Each group's correlation is compared with every other group's using
    Fisher's z-test for independent correlations (standard error scaled by
    1.06 for Spearman), with Holm correction across the pairs.

    Returns one row per pair: group_1, group_2, r_1, r_2, difference, z,
    p_value, p_adjusted, significant (p_adjusted < 0.05).
    """
    from scipy import stats

    results = {
        name: correlation_with_ci(part[x], part[y], method=method)
        for name, part in df.groupby(group)
    }

    factor = 1.06 if method == "spearman" else 1.0
    names = list(results)

    rows = []

    for i, first in enumerate(names):
        for second in names[i + 1:]:

            a, b = results[first], results[second]

            if np.isnan(a["coefficient"]) or np.isnan(b["coefficient"]):
                continue

            se = factor * np.sqrt(1 / (a["n"] - 3) + 1 / (b["n"] - 3))
            z = (
                np.arctanh(a["coefficient"]) - np.arctanh(b["coefficient"])
            ) / se

            rows.append(
                {
                    "group_1": first,
                    "group_2": second,
                    "r_1": a["coefficient"],
                    "r_2": b["coefficient"],
                    "difference": a["coefficient"] - b["coefficient"],
                    "z": z,
                    "p_value": 2 * stats.norm.sf(abs(z))
                }
            )

    result = pd.DataFrame(
        rows,
        columns=[
            "group_1", "group_2", "r_1", "r_2",
            "difference", "z", "p_value"
        ]
    )

    result["p_adjusted"] = (
        _holm_adjust(result["p_value"]) if len(result) else []
    )
    result["significant"] = result["p_adjusted"] < 0.05

    return result


def _correlation_label(r):
    """Effect-size label for a correlation: |r| <0.1, <0.3, <0.5, else."""
    strength = abs(r)

    if strength < 0.1:
        return "negligible"
    if strength < 0.3:
        return "small"
    if strength < 0.5:
        return "medium"
    return "large"


def partial_spearman(df, x, y, controls, confidence=0.95):
    """
    Spearman-type correlation between x and y after removing the effect of
    categorical controls.

    x and y are converted to ranks, each is regressed on dummy variables
    for the ``controls`` columns, and the residuals are correlated. This
    asks: within groups defined by the controls, do higher x go with higher
    (or lower) y?

    The interval and p-value use a normal approximation with standard error
    1.06 / sqrt(n - k - 3), where k is the number of dummy variables.

    Returns a dict: coefficient, p_value, ci_low, ci_high, n, controls
    (number of dummy variables), effect_size.
    """
    from scipy import stats

    data = df[[x, y] + list(controls)].dropna()

    dummies = pd.get_dummies(data[list(controls)], drop_first=True, dtype=float)
    design = np.column_stack([np.ones(len(data)), dummies.to_numpy()])

    def residuals(values):
        beta = np.linalg.lstsq(design, values, rcond=None)[0]
        return values - design @ beta

    rank_x = residuals(data[x].rank().to_numpy(dtype=float))
    rank_y = residuals(data[y].rank().to_numpy(dtype=float))

    r = float(np.corrcoef(rank_x, rank_y)[0, 1])

    n = len(data)
    k = design.shape[1] - 1

    se = 1.06 / np.sqrt(n - k - 3)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    critical = stats.norm.ppf(0.5 + confidence / 2)

    return {
        "coefficient": r,
        "p_value": float(2 * stats.norm.sf(abs(z) / se)),
        "ci_low": float(np.tanh(z - critical * se)),
        "ci_high": float(np.tanh(z + critical * se)),
        "n": n,
        "controls": k,
        "effect_size": _correlation_label(r)
    }


def ols_robust(
    df,
    outcome,
    numeric=(),
    categorical=(),
    cluster=None,
    confidence=0.95
):
    """
    Ordinary least squares with robust standard errors, using numpy only.

    Parameters
    ----------
    outcome : str
        Numeric column to explain.
    numeric : list of str
        Numeric predictors, entered as they are.
    categorical : list of str
        Categorical predictors, entered as dummy variables with the first
        category (in category order, else alphabetical) as the baseline.
    cluster : str, optional
        Column identifying clusters (e.g. customer_id). With it, standard
        errors are cluster-robust and allow lines of one cluster to be
        correlated; without it, heteroskedasticity-robust (HC1) errors are
        used. Inference uses a t distribution with (clusters - 1) degrees
        of freedom when clustered.

    Returns
    -------
    (table, info). table has coef, std_err, t, p_value, ci_low, ci_high per
    term; info has n, r_squared, clusters and k (number of terms).
    """
    from scipy import stats

    columns = [outcome] + list(numeric) + list(categorical)

    if cluster is not None:
        columns.append(cluster)

    data = df[columns].dropna()

    parts = [data[list(numeric)].astype(float)] if len(numeric) else []

    if len(categorical):
        parts.append(
            pd.get_dummies(
                data[list(categorical)], drop_first=True, dtype=float
            )
        )

    X = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=data.index)
    X.insert(0, "const", 1.0)

    design = X.to_numpy()
    y = data[outcome].to_numpy(dtype=float)

    n, k = design.shape

    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    resid = y - design @ beta

    bread = np.linalg.pinv(design.T @ design)

    scores = design * resid[:, None]

    if cluster is None:
        meat = scores.T @ scores
        covariance = bread @ meat @ bread * n / (n - k)
        dof = n - k
        clusters = None
    else:
        cluster_sums = pd.DataFrame(scores).groupby(
            data[cluster].to_numpy()
        ).sum().to_numpy()
        clusters = cluster_sums.shape[0]
        meat = cluster_sums.T @ cluster_sums
        covariance = (
            bread @ meat @ bread
            * clusters / (clusters - 1) * (n - 1) / (n - k)
        )
        dof = clusters - 1

    std_err = np.sqrt(np.diag(covariance))
    t_values = beta / std_err
    p_values = 2 * stats.t.sf(np.abs(t_values), dof)
    critical = stats.t.ppf(0.5 + confidence / 2, dof)

    table = pd.DataFrame(
        {
            "coef": beta,
            "std_err": std_err,
            "t": t_values,
            "p_value": p_values,
            "ci_low": beta - critical * std_err,
            "ci_high": beta + critical * std_err
        },
        index=X.columns
    )

    total = ((y - y.mean()) ** 2).sum()

    info = {
        "n": n,
        "k": k,
        "clusters": clusters,
        "dof": int(dof),
        "covariance": pd.DataFrame(covariance, index=X.columns, columns=X.columns),
        "r_squared": float(1 - (resid ** 2).sum() / total) if total > 0 else float("nan")
    }

    return table, info


def wald_test(table, info, terms):
    """
    Joint F-test that several coefficients are all zero.

    Uses the robust covariance matrix from ``ols_robust``, so it respects
    the same clustering. Typical use: test all interaction terms at once.

    Returns a dict with f_statistic, df_numerator, df_denominator, p_value.
    """
    from scipy import stats

    terms = list(terms)

    beta = table.loc[terms, "coef"].to_numpy()
    covariance = info["covariance"].loc[terms, terms].to_numpy()

    q = len(terms)
    f_statistic = float(beta @ np.linalg.solve(covariance, beta) / q)

    return {
        "f_statistic": f_statistic,
        "df_numerator": q,
        "df_denominator": info["dof"],
        "p_value": float(stats.f.sf(f_statistic, q, info["dof"]))
    }


def linear_combination(table, info, weights, confidence=0.95):
    """
    Estimate, standard error and interval for a weighted sum of coefficients.

    ``weights`` maps term names to weights, e.g. {"discount": 1,
    "discount_x_Corporate": 1} gives the discount slope for the segment
    whose interaction term is discount_x_Corporate.

    Returns a dict: estimate, std_err, ci_low, ci_high, p_value.
    """
    from scipy import stats

    names = list(weights)
    w = np.array([weights[name] for name in names], dtype=float)

    beta = table.loc[names, "coef"].to_numpy()
    covariance = info["covariance"].loc[names, names].to_numpy()

    estimate = float(w @ beta)
    std_err = float(np.sqrt(w @ covariance @ w))

    dof = info["dof"]
    critical = stats.t.ppf(0.5 + confidence / 2, dof)

    return {
        "estimate": estimate,
        "std_err": std_err,
        "ci_low": estimate - critical * std_err,
        "ci_high": estimate + critical * std_err,
        "p_value": float(2 * stats.t.sf(abs(estimate / std_err), dof))
    }


# .....................................
# Product analysis
# .....................................

def classify_margin_status(ci_table, company_margin):
    """
    Label each row of a bootstrap_margin_ci table against the company margin.

    Underperforming : the whole interval lies below the company margin.
    Outperforming   : the whole interval lies above it.
    In line         : the interval contains the company margin.
    """
    def label(row):
        if row["ci_high"] < company_margin:
            return "Underperforming"
        if row["ci_low"] > company_margin:
            return "Outperforming"
        return "In line with company"

    return ci_table.apply(label, axis=1)


def _mode(series):
    """Most frequent value of a series (first one on ties)."""
    return series.mode().iloc[0]


def product_summary(df, key="product_id", label="product_name"):
    """
    One row per product with sales, profit, margin and loss-making lines.

    Products are identified by ``key`` (product_id when available, because
    one product_id can carry several spellings of the name). The name,
    category and sub-category shown are the most frequent ones for that key.

    Columns: product_name, category, sub_category, order_lines,
    total_sales, total_profit, profit_margin_pct, average_discount,
    loss_line_share_pct. Sorted by total_profit, worst first.
    """
    if key not in df.columns:
        key = "product_name"

    spec = {
        "category": ("category", _mode),
        "sub_category": ("sub_category", _mode),
        "order_lines": ("profit", "size"),
        "total_sales": ("sales", "sum"),
        "total_profit": ("profit", "sum"),
        "average_discount": ("discount", "mean"),
        "loss_lines": ("profit", lambda s: (s < 0).sum())
    }

    if key != label:
        spec["product_name"] = (label, _mode)

    table = df.groupby(key).agg(**spec)

    if key == label:
        table["product_name"] = table.index

    table["profit_margin_pct"] = (
        table["total_profit"] / table["total_sales"] * 100
    )

    table["loss_line_share_pct"] = (
        table["loss_lines"] / table["order_lines"] * 100
    )

    columns = [
        "product_name", "category", "sub_category", "order_lines",
        "total_sales", "total_profit", "profit_margin_pct",
        "average_discount", "loss_line_share_pct"
    ]

    return table[columns].sort_values("total_profit")


def consistently_loss_making(
    products,
    min_lines=5,
    min_loss_share_pct=50
):
    """
    Products that are consistently loss-making (BRD definition): negative
    total profit AND at least ``min_loss_share_pct`` percent of their lines
    loss-making, with at least ``min_lines`` lines.

    Returns the matching rows of a product_summary table, worst first.
    """
    mask = (
        (products["order_lines"] >= min_lines)
        & (products["total_profit"] < 0)
        & (products["loss_line_share_pct"] >= min_loss_share_pct)
    )

    return products[mask].sort_values("total_profit")


def classify_products(
    products,
    min_lines=5,
    min_loss_share_pct=50,
    promote_margin_quantile=0.75,
    review_margin_quantile=0.25
):
    """
    Suggest an action for each product.

    Only products with at least ``min_lines`` lines are assessed; the rest
    are labelled 'Not assessed (too few lines)'. Among assessed products:

    - 'Review: consistently loss-making': meets the BRD definition.
    - 'Promote': margin at or above the promote quantile of assessed
      products, positive total profit, and not loss-making.
    - 'Review: low margin, material sales': margin at or below the review
      quantile and sales above the median of assessed products.
    - 'Maintain': everything else.

    The quantile cut-offs are working assumptions, not business rules.

    Returns (table with a 'recommendation' column, dict of cut-offs used).
    """
    assessed = products["order_lines"] >= min_lines
    pool = products[assessed]

    high_margin = pool["profit_margin_pct"].quantile(promote_margin_quantile)
    low_margin = pool["profit_margin_pct"].quantile(review_margin_quantile)
    median_sales = pool["total_sales"].median()

    loss_making = products.index.isin(
        consistently_loss_making(
            products, min_lines, min_loss_share_pct
        ).index
    )

    recommendation = pd.Series(
        "Not assessed (too few lines)", index=products.index
    )

    recommendation[assessed] = "Maintain"

    recommendation[
        assessed
        & (products["profit_margin_pct"] <= low_margin)
        & (products["total_sales"] >= median_sales)
    ] = "Review: low margin, material sales"

    recommendation[
        assessed
        & (products["profit_margin_pct"] >= high_margin)
        & (products["total_profit"] > 0)
    ] = "Promote"

    recommendation[loss_making] = "Review: consistently loss-making"

    cutoffs = {
        "min_lines": min_lines,
        "promote_margin_pct": float(high_margin),
        "review_margin_pct": float(low_margin),
        "median_sales_assessed": float(median_sales)
    }

    return products.assign(recommendation=recommendation), cutoffs


def loss_concentration(products):
    """
    How concentrated are product-level losses?

    Looks only at products whose total profit is negative and reports how
    many of them account for 50% and 80% of the combined loss.

    Returns a dict with n_products, n_loss_products, total_loss,
    products_for_50pct, products_for_80pct, top10_share_pct and
    cumulative_share (a Series, worst product first).
    """
    losers = products[products["total_profit"] < 0].sort_values("total_profit")

    total = losers["total_profit"].sum()

    if len(losers) == 0:
        return {
            "n_products": len(products),
            "n_loss_products": 0,
            "total_loss": 0.0,
            "products_for_50pct": 0,
            "products_for_80pct": 0,
            "top10_share_pct": float("nan"),
            "cumulative_share": pd.Series(dtype=float)
        }

    cumulative = losers["total_profit"].cumsum() / total

    return {
        "n_products": len(products),
        "n_loss_products": len(losers),
        "total_loss": float(total),
        "products_for_50pct": int((cumulative < 0.5).sum() + 1),
        "products_for_80pct": int((cumulative < 0.8).sum() + 1),
        "top10_share_pct": float(
            losers["total_profit"].head(10).sum() / total * 100
        ),
        "cumulative_share": cumulative
    }


# .....................................
# Trends over time
# .....................................

def monthly_summary(df, date_col="order_date"):
    """
    One row per calendar month between the first and last order, including
    months with no orders (counts and totals are 0; ratios are NaN).

    Columns: orders (distinct order_id), order_lines, customers, sales,
    profit, average_discount (mean over lines), profit_margin_pct
    (sum(profit) / sum(sales) * 100) and loss_making_share_pct (share of
    lines with profit < 0). The index is the first day of each month.
    """
    month = df[date_col].dt.to_period("M").dt.to_timestamp()

    table = (
        df.assign(month=month)
        .groupby("month")
        .agg(
            orders=("order_id", "nunique"),
            order_lines=("profit", "size"),
            customers=("customer_id", "nunique"),
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            average_discount=("discount", "mean"),
            loss_lines=("profit", lambda s: (s < 0).sum())
        )
    )

    full_range = pd.date_range(table.index.min(), table.index.max(), freq="MS")
    table = table.reindex(full_range)

    for column in ["orders", "order_lines", "customers", "sales", "profit", "loss_lines"]:
        table[column] = table[column].fillna(0)

    sales = table["sales"].where(table["sales"] > 0)
    lines = table["order_lines"].where(table["order_lines"] > 0)

    table["profit_margin_pct"] = table["profit"] / sales * 100
    table["loss_making_share_pct"] = table["loss_lines"] / lines * 100

    table.index.name = "month"

    return table.drop(columns="loss_lines")


def year_over_year(table, columns=("orders", "sales", "profit"), periods=12):
    """
    Change against the same month one year earlier (``periods`` rows back).

    Volume columns (orders, sales, profit, ...) give percentage change.
    Columns whose name ends in ``_pct`` (margins, shares) give the change
    in percentage points instead, because a percentage change of a
    percentage is hard to read. A prior value of zero gives NaN.

    Returns a DataFrame with one ``<column>_yoy_pct`` column per volume
    column and one ``<column>_yoy_pp`` column per ``_pct`` column.
    """
    result = pd.DataFrame(index=table.index)

    for column in columns:
        previous = table[column].shift(periods)

        if column.endswith("_pct"):
            result[f"{column}_yoy_pp"] = table[column] - previous
        else:
            change = (table[column] / previous.where(previous != 0) - 1) * 100
            result[f"{column}_yoy_pct"] = change.replace([np.inf, -np.inf], np.nan)

    return result


def seasonal_ratios(table, column):
    """
    Each month's value as a percentage of its own year's monthly average.

    A value of 100 means "an average month of that year". Dividing by the
    year's own average removes growth or decline between years, so what
    remains is the within-year pattern. Only calendar years with all twelve
    months are used.

    Returns a DataFrame: one row per year, columns 1 to 12 (calendar month).
    """
    data = table[[column]].copy()
    data["year"] = data.index.year
    data["month"] = data.index.month

    complete = data.groupby("year")[column].transform("size") == 12
    data = data[complete]

    wide = data.pivot(index="year", columns="month", values=column)

    yearly_average = wide.mean(axis=1).where(lambda s: s != 0)

    return wide.div(yearly_average, axis=0) * 100


def seasonal_index(table, column):
    """
    Seasonal index by calendar month: the average, across years, of the
    value as a percentage of its year's monthly average (100 = average).

    Columns: index (mean), std, min, max across years, and n_years.
    """
    ratios = seasonal_ratios(table, column)

    return pd.DataFrame(
        {
            "index": ratios.mean(),
            "std": ratios.std(),
            "min": ratios.min(),
            "max": ratios.max(),
            "n_years": ratios.count()
        }
    )


def seasonality_test(table, column, n_perm=5000, seed=42):
    """
    Is the monthly pattern stronger than chance?

    Statistic: the spread (standard deviation) of the twelve seasonal
    index values. Under the null of no seasonality, which month a value
    fell in is irrelevant, so the twelve ratios of each year are shuffled
    independently and the spread recomputed. The p-value is the share of
    shuffles at least as spread out as the real data. This keeps each
    year's level fixed and needs no distributional assumption, which suits
    a small number of years.

    Also returns eta_squared: the share of the variation in the ratios
    explained by calendar month.

    Returns a dict: spread, p_value, eta_squared, n_years, n_perm.
    """
    ratios = seasonal_ratios(table, column).to_numpy()

    n_years = ratios.shape[0]

    if n_years < 2:
        return {
            "spread": float("nan"), "p_value": float("nan"),
            "eta_squared": float("nan"), "n_years": n_years, "n_perm": 0
        }

    observed = ratios.mean(axis=0).std()

    rng = np.random.default_rng(seed)

    exceed = 0

    for _ in range(n_perm):
        shuffled = rng.permuted(ratios, axis=1)

        if shuffled.mean(axis=0).std() >= observed:
            exceed += 1

    grand = ratios.mean()
    between = n_years * ((ratios.mean(axis=0) - grand) ** 2).sum()
    total = ((ratios - grand) ** 2).sum()

    return {
        "spread": float(observed),
        "p_value": float((exceed + 1) / (n_perm + 1)),
        "eta_squared": float(between / total) if total > 0 else float("nan"),
        "n_years": int(n_years),
        "n_perm": n_perm
    }


def seasonal_consistency(table, column):
    """
    Does each year follow the pattern of the other years?

    For every year, the Spearman correlation between that year's twelve
    monthly ratios and the average ratios of all the OTHER years. Values
    near 1 mean the pattern repeats; near 0 means it does not.
    """
    ratios = seasonal_ratios(table, column)

    rows = []

    for year in ratios.index:
        others = ratios.drop(index=year).mean()

        rows.append(
            {
                "year": year,
                "spearman_with_other_years": ratios.loc[year].corr(others, method="spearman")
            }
        )

    return pd.DataFrame(rows).set_index("year")


def decompose_monthly(table, column, model="multiplicative", period=12):
    """
    Classical decomposition of a monthly series into trend, seasonal and
    remainder parts.

    - trend: a centred 2 x 12 moving average (needs 6 months either side,
      so the first and last 6 months have no trend value)
    - seasonal: the average of observed / trend (or observed - trend) for
      each calendar month, rescaled to average 1 (or 0)
    - remainder: what trend and seasonality leave unexplained
    - seasonally_adjusted: observed with the seasonal part removed

    model='multiplicative' suits series that must stay positive and whose
    seasonal swings grow with the level (orders, sales). model='additive'
    suits series that can be zero or negative (profit).

    Returns a DataFrame with observed, trend, seasonal, seasonally_adjusted
    and remainder, on the same index as ``table``.
    """
    if model not in ("multiplicative", "additive"):
        raise ValueError("model must be 'multiplicative' or 'additive'")

    observed = table[column].astype(float)

    if len(observed) < 2 * period:
        raise ValueError(f"Need at least {2 * period} months, found {len(observed)}.")

    half = period // 2

    weights = np.r_[0.5, np.ones(period - 1), 0.5] / period
    values = observed.to_numpy()

    trend = np.full(len(values), np.nan)
    trend[half:len(values) - half] = np.convolve(values, weights[::-1], mode="valid")

    trend = pd.Series(trend, index=observed.index)

    if model == "multiplicative":
        detrended = observed / trend
    else:
        detrended = observed - trend

    by_month = detrended.groupby(observed.index.month).mean()

    if model == "multiplicative":
        by_month = by_month / by_month.mean()
    else:
        by_month = by_month - by_month.mean()

    seasonal = pd.Series(
        observed.index.month.map(by_month).to_numpy(dtype=float),
        index=observed.index
    )

    if model == "multiplicative":
        adjusted = observed / seasonal
        remainder = observed / (trend * seasonal)
    else:
        adjusted = observed - seasonal
        remainder = observed - trend - seasonal

    return pd.DataFrame(
        {
            "observed": observed,
            "trend": trend,
            "seasonal": seasonal,
            "seasonally_adjusted": adjusted,
            "remainder": remainder
        }
    )


def trend_growth(
    table,
    column,
    log=True,
    n_boot=2000,
    block=3,
    confidence=0.95,
    seed=42
):
    """
    Underlying growth of a monthly series, allowing for seasonality, with an
    interval that allows for month-to-month dependence.

    One regression is fitted: the series (or its logarithm when log=True)
    on a time trend plus a separate effect for each calendar month. The time
    coefficient is the growth with seasonality held fixed. Fitting trend and
    month effects together is better calibrated than first adjusting the
    series and then fitting a line through it.

    The interval comes from a moving-block bootstrap: residuals (rescaled
    for the parameters used up) are resampled in blocks of ``block``
    consecutive months, so autocorrelated noise is not treated as
    independent. In simulations with independent noise and four years of
    data, the 95% intervals covered the true growth about 90 to 95% of the
    time; they will be too narrow if the dependence is long-lasting.

    log=True  -> annual_growth_pct: compound percentage growth per year
                 (needs a strictly positive series).
    log=False -> annual_change: change per year in the series' own units.

    Returns a dict: slope_per_month, annual_growth_pct (or annual_change)
    with _ci_low and _ci_high, and n_months.
    """
    series = table[column].dropna()

    values = series.to_numpy(dtype=float)
    months = series.index.month.to_numpy()
    n = len(values)

    # Time in months since the first observation (gaps keep their real spacing)
    t = (
        (series.index.year - series.index[0].year) * 12
        + (series.index.month - series.index[0].month)
    ).to_numpy(dtype=float) if n else np.array([])

    if n < 24:
        raise ValueError(f"Need at least 24 months, found {n}.")

    if log:
        if (values <= 0).any():
            raise ValueError("log=True needs a strictly positive series.")
        values = np.log(values)

    columns = [np.ones(n), t]

    for month in range(2, 13):
        columns.append((months == month).astype(float))

    design = np.column_stack(columns)

    beta = np.linalg.lstsq(design, values, rcond=None)[0]
    fitted = design @ beta

    residuals = (values - fitted) * np.sqrt(n / (n - design.shape[1]))

    rng = np.random.default_rng(seed)

    starts_available = n - block + 1
    blocks_needed = int(np.ceil(n / block))

    slopes = np.empty(n_boot)

    for i in range(n_boot):
        starts = rng.integers(0, starts_available, size=blocks_needed)
        resampled = np.concatenate([residuals[s:s + block] for s in starts])[:n]
        slopes[i] = np.linalg.lstsq(design, fitted + resampled, rcond=None)[0][1]

    lower = (1 - confidence) / 2 * 100
    upper = (1 + confidence) / 2 * 100
    low, high = np.percentile(slopes, [lower, upper])

    slope = float(beta[1])

    if log:
        def convert(value):
            return float((np.exp(12 * value) - 1) * 100)

        key = "annual_growth_pct"
    else:
        def convert(value):
            return float(12 * value)

        key = "annual_change"

    return {
        "slope_per_month": slope,
        key: convert(slope),
        f"{key}_ci_low": convert(low),
        f"{key}_ci_high": convert(high),
        "n_months": n
    }


def monthly_summary_by(df, group, start=None, end=None, date_col="order_date"):
    """
    Monthly orders, sales, profit and margin for each value of ``group``.

    Every group gets a row for every month between ``start`` and ``end``
    (default: the first and last order month), with 0 for months in which
    it sold nothing, so the groups line up on the same calendar.

    Returns a DataFrame indexed by (group, month) with orders, order_lines,
    sales, profit, profit_margin_pct and loss_making_share_pct.
    """
    month = df[date_col].dt.to_period("M").dt.to_timestamp()
    frame = df.assign(month=month)

    first = pd.Timestamp(start) if start is not None else frame["month"].min()
    last = pd.Timestamp(end) if end is not None else frame["month"].max()

    frame = frame[(frame["month"] >= first) & (frame["month"] <= last)]

    table = (
        frame.groupby([group, "month"])
        .agg(
            orders=("order_id", "nunique"),
            order_lines=("profit", "size"),
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            loss_lines=("profit", lambda s: (s < 0).sum())
        )
    )

    full_index = pd.MultiIndex.from_product(
        [sorted(df[group].dropna().unique()), pd.date_range(first, last, freq="MS")],
        names=[group, "month"]
    )

    table = table.reindex(full_index).fillna(0)

    sales = table["sales"].where(table["sales"] > 0)
    lines = table["order_lines"].where(table["order_lines"] > 0)

    table["profit_margin_pct"] = table["profit"] / sales * 100
    table["loss_making_share_pct"] = table["loss_lines"] / lines * 100

    return table.drop(columns="loss_lines")


def profit_change_decomposition(df, group, period_a, period_b, date_col="order_date"):
    """
    Where did the change in profit between two calendar years come from?

    For each group (category, region, discount class, ...) the change in
    profit is split exactly into

    - sales_effect  = (sales_b - sales_a) * margin_a
                      what the change in sales would add at the old margin
    - margin_effect = sales_b * (margin_b - margin_a)
                      what the change in margin adds on the new sales

    so sales_effect + margin_effect = profit_b - profit_a. Margins are
    sum(profit) / sum(sales) within the group and year. A group with no
    sales in year A is treated as pure entry (its whole change is the sales
    effect); a group with no sales in year B as pure exit.

    Returns one row per group plus a 'TOTAL' row, sorted by change.
    """
    years = df[date_col].dt.year

    def totals(year):
        return df[years == year].groupby(group).agg(
            sales=("sales", "sum"), profit=("profit", "sum")
        )

    first = totals(period_a).add_suffix("_a")
    second = totals(period_b).add_suffix("_b")

    table = first.join(second, how="outer").fillna(0)

    table["change"] = table["profit_b"] - table["profit_a"]

    has_both = (table["sales_a"] > 0) & (table["sales_b"] > 0)

    margin_a = table["profit_a"] / table["sales_a"].where(table["sales_a"] > 0)
    margin_b = table["profit_b"] / table["sales_b"].where(table["sales_b"] > 0)

    table["sales_effect"] = np.where(
        has_both,
        (table["sales_b"] - table["sales_a"]) * margin_a,
        table["change"]
    )
    table["margin_effect"] = np.where(
        has_both,
        table["sales_b"] * (margin_b - margin_a),
        0.0
    )

    table = table.sort_values("change")

    total = table.sum()
    total.name = "TOTAL"

    return pd.concat([table, total.to_frame().T])


# ..........................
# Operational Analysis
# ..........................

def order_table(df):
    """
    One row per order (distinct order_id).

    Ship mode, ship date and shipping time are order-level attributes, so
    tests about shipping should use this table rather than order lines:
    lines of the same order share them and are not independent.

    Columns: order_date, ship_mode, region, segment, days_to_ship, lines,
    sales, profit, average_discount, is_loss_making_order (profit < 0).
    Attributes that are constant within an order are taken from its first
    line.
    """
    table = df.groupby("order_id").agg(
        order_date=("order_date", "first"),
        ship_mode=("ship_mode", "first"),
        region=("region", "first"),
        segment=("segment", "first"),
        days_to_ship=("days_to_ship", "first"),
        lines=("profit", "size"),
        sales=("sales", "sum"),
        profit=("profit", "sum"),
        average_discount=("discount", "mean")
    )

    table["is_loss_making_order"] = table["profit"] < 0

    return table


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


def signed_log(values):
    """
    Log transform that keeps the sign: sign(x) * log(1 + |x|).

    Used for variables that are heavily skewed but can be negative
    (such as customer profit), where a plain log is undefined.
    """
    values = np.asarray(values, dtype=float)

    return np.sign(values) * np.log1p(np.abs(values))


def customer_rfm(df, reference_date=None):
    """
    Customer-level RFM table (one row per customer_id).

    Core features
    -------------
    recency_days    : days from the customer's last order to the reference
                      date (smaller is more recent)
    frequency       : number of distinct orders
    monetary_sales  : total sales
    monetary_profit : total profit

    Descriptive columns (not meant for clustering) include segment, lines,
    quantity, tenure_days, average_order_value, profit_margin_pct
    (sum(profit) / sum(sales)), average_discount and
    loss_making_share_pct (share of the customer's lines with profit < 0).

    Parameters
    ----------
    reference_date : Timestamp, optional
        Fixed "today" for recency. Defaults to the day after the last
        order in the data, so results do not change with the run date.
    """
    if reference_date is None:
        reference_date = df["order_date"].max() + pd.Timedelta(days=1)

    table = df.groupby("customer_id").agg(
        segment=("segment", "first"),
        first_order=("order_date", "min"),
        last_order=("order_date", "max"),
        frequency=("order_id", "nunique"),
        lines=("profit", "size"),
        quantity=("quantity", "sum"),
        monetary_sales=("sales", "sum"),
        monetary_profit=("profit", "sum"),
        average_discount=("discount", "mean"),
        loss_lines=("profit", lambda s: (s < 0).sum())
    )

    table["recency_days"] = (reference_date - table["last_order"]).dt.days
    table["tenure_days"] = (table["last_order"] - table["first_order"]).dt.days
    table["average_order_value"] = table["monetary_sales"] / table["frequency"]
    table["profit_margin_pct"] = (
        table["monetary_profit"] / table["monetary_sales"] * 100
    )
    table["loss_making_share_pct"] = table["loss_lines"] / table["lines"] * 100

    return table.drop(columns=["loss_lines", "first_order", "last_order"])


def name_clusters(
    z_means,
    mean_profit,
    value_cut=0.75,
    recency_cut=0.75,
    low_cut=-0.5
):
    """
    Give behavioural clusters readable names using fixed rules.

    Parameters
    ----------
    z_means : DataFrame
        One row per cluster; columns recency_days, frequency,
        monetary_sales, monetary_profit holding the cluster's mean in
        standardised (z-score) units.
    mean_profit : Series
        Mean total profit per customer in each cluster, in currency.

    Rules, applied in this order (cut-offs are working assumptions):
    1. mean profit below zero                      -> Loss-making
    2. value >= value_cut and recency <= 0         -> Champions
    3. value >= value_cut and recency >= recency_cut -> High-value, lapsing
    4. recency >= recency_cut                      -> Lapsed
    5. value <= low_cut                            -> Low-value
    6. otherwise                                   -> Core
    where value is the mean z-score of frequency, monetary_sales and
    monetary_profit.

    Returns a Series of names indexed by cluster. Duplicate names get the
    cluster number appended so every name is unique.
    """
    value = z_means[["frequency", "monetary_sales", "monetary_profit"]].mean(axis=1)

    names = {}

    for cluster in z_means.index:
        recency = z_means.loc[cluster, "recency_days"]

        if mean_profit[cluster] < 0:
            name = "Loss-making"
        elif value[cluster] >= value_cut and recency <= 0:
            name = "Champions"
        elif value[cluster] >= value_cut and recency >= recency_cut:
            name = "High-value, lapsing"
        elif recency >= recency_cut:
            name = "Lapsed"
        elif value[cluster] <= low_cut:
            name = "Low-value"
        else:
            name = "Core"

        names[cluster] = name

    counts = pd.Series(names).value_counts()

    return pd.Series(
        {
            cluster: (
                name if counts[name] == 1 else f"{name} (cluster {cluster})"
            )
            for cluster, name in names.items()
        }
    )


def largest_fall(table):
    """
    Name the group whose profit fell the most, or say that none fell.

    ``table`` is a profit-change decomposition with a TOTAL row. Calling the
    smallest rise a "fall" would be wrong when every group gained.
    """
    body = table.drop(index="TOTAL")["change"]
    worst = body.idxmin()

    if body[worst] >= 0:
        return "none (every group rose)"

    return f"{worst} ({body[worst]:+,.0f})"
