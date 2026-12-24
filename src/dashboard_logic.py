"""
dashboard_logic.py

The calculations behind the Streamlit dashboard, kept free of Streamlit so
they can be tested on their own.

Definitions follow the Business Requirements Document (v2), section 4:
a row is an ORDER LINE, an ORDER is a distinct order_id, a LOSS-MAKING LINE
has profit < 0, and profit margin is sum(profit) / sum(sales).
"""

import numpy as np
import pandas as pd

from analysis import (
    analyze_discount_bands,
    bootstrap_margin_ci,
    bootstrap_mean_ci,
    classify_margin_status,
    classify_products,
    compare_group_correlations,
    consistently_loss_making,
    correlation_with_ci,
    customer_rfm,
    decompose_monthly,
    discount_profit_by_group,
    discount_threshold,
    dunn_posthoc,
    holm_adjust,
    kruskal_effect,
    loss_concentration,
    monthly_summary,
    name_clusters,
    ols_robust,
    order_table,
    partial_spearman,
    product_summary,
    profit_by_discount_level,
    profit_change_decomposition,
    profit_margin,
    seasonal_consistency,
    seasonal_index,
    seasonality_test,
    signed_log,
    summarise_by,
    trend_growth,
    year_over_year
)


def apply_filters(
    df,
    regions=None,
    categories=None,
    segments=None,
    years=None,
    discount_range=None
):
    """
    Keep the order lines that match every filter that is given.

    A filter left as None is not applied. ``years`` are calendar years of
    the order date; ``discount_range`` is an inclusive (low, high) pair of
    discount fractions.
    """
    mask = pd.Series(True, index=df.index)

    if regions is not None:
        mask &= df["region"].isin(regions)

    if categories is not None:
        mask &= df["category"].isin(categories)

    if segments is not None:
        mask &= df["segment"].isin(segments)

    if years is not None:
        mask &= df["order_date"].dt.year.isin(years)

    if discount_range is not None:
        low, high = discount_range
        mask &= df["discount"].between(low, high)

    return df[mask]


def kpi_summary(df):
    """
    Headline figures for a set of order lines.

    Returns a dict: sales, profit, profit_margin_pct (sum(profit) /
    sum(sales) * 100, NaN if there are no sales), orders (distinct
    order_id), order_lines, average_discount_pct (mean over lines) and
    loss_making_share_pct (share of lines with profit < 0).
    """
    if len(df) == 0:
        return {
            "sales": 0.0,
            "profit": 0.0,
            "profit_margin_pct": np.nan,
            "orders": 0,
            "order_lines": 0,
            "average_discount_pct": np.nan,
            "loss_making_share_pct": np.nan
        }

    sales = float(df["sales"].sum())
    profit = float(df["profit"].sum())

    return {
        "sales": sales,
        "profit": profit,
        "profit_margin_pct": profit / sales * 100 if sales > 0 else np.nan,
        "orders": int(df["order_id"].nunique()),
        "order_lines": int(len(df)),
        "average_discount_pct": float(df["discount"].mean() * 100),
        "loss_making_share_pct": float((df["profit"] < 0).mean() * 100)
    }


def kpi_changes(df):
    """
    Compare the latest calendar year in ``df`` with the year before it.

    Returns None unless both years are present. Otherwise a dict with
    latest_year, previous_year and the changes: sales_pct, profit_pct and
    orders_pct as percentage changes (NaN if the earlier value is zero or
    negative), and margin_pp, discount_pp and loss_share_pp as changes in
    percentage points.

    Only years present in ``df`` are compared, so the result depends on the
    filters applied to it.
    """
    if len(df) == 0:
        return None

    years = df["order_date"].dt.year
    latest = int(years.max())
    previous = latest - 1

    if previous not in set(years.unique()):
        return None

    now = kpi_summary(df[years == latest])
    before = kpi_summary(df[years == previous])

    def pct(new, old):
        return (new / old - 1) * 100 if old > 0 else np.nan

    return {
        "latest_year": latest,
        "previous_year": previous,
        "sales_pct": pct(now["sales"], before["sales"]),
        "profit_pct": pct(now["profit"], before["profit"]),
        "orders_pct": pct(now["orders"], before["orders"]),
        "margin_pp": now["profit_margin_pct"] - before["profit_margin_pct"],
        "discount_pp": now["average_discount_pct"] - before["average_discount_pct"],
        "loss_share_pp": now["loss_making_share_pct"] - before["loss_making_share_pct"]
    }


MIN_LINES_FOR_STATUS = 30


def group_overview(df, group, n_boot=500, seed=42, min_lines=MIN_LINES_FOR_STATUS):
    """
    Performance of each value of ``group`` (region, category, ...).

    Returns (table, company_margin). The table is indexed by group and has
    total_sales, total_profit, order_lines, orders, profit_margin_pct
    (sum(profit) / sum(sales) * 100), loss_making_share_pct, the group's
    share of the selection's sales and profit, a 95% bootstrap interval for
    the margin (ci_low, ci_high) and a status:

    Underperforming : the whole interval is below the selection's margin
    Outperforming   : the whole interval is above it
    In line with company : the interval contains it

    Intervals resample order lines, which treats lines as independent, so
    they are somewhat optimistic. company_margin is the margin of the
    selection passed in, so it changes with the filters.

    A bootstrap interval from only a handful of lines is misleadingly
    narrow, so a group with fewer than ``min_lines`` order lines gets no
    interval and the status "Too few lines to judge". This matters on the
    dashboard, where filters can shrink a group to almost nothing.
    """
    table = summarise_by(df, group)

    table["orders"] = df.groupby(group)["order_id"].nunique()
    table["sales_share_pct"] = table["total_sales"] / table["total_sales"].sum() * 100
    table["profit_share_pct"] = table["total_profit"] / table["total_profit"].sum() * 100

    intervals = bootstrap_margin_ci(df, group, n_boot=n_boot, seed=seed)
    table = table.join(intervals[["ci_low", "ci_high"]])

    company_margin = profit_margin(df)
    table["status"] = classify_margin_status(table, company_margin)

    too_few = table["order_lines"] < min_lines
    table.loc[too_few, ["ci_low", "ci_high"]] = np.nan
    table.loc[too_few, "status"] = "Too few lines to judge"

    return table, company_margin


def describe_groups(table, company_margin, noun="region", unit="order lines"):
    """
    Plain-English sentences summarising a ``group_overview`` table, so
    captions follow the filters instead of being typed in.
    """
    margins = table["profit_margin_pct"].dropna()

    if margins.empty:
        return [f"No {noun} has any sales in the current selection."]

    best, worst = margins.idxmax(), margins.idxmin()

    if len(margins) == 1:
        sentences = [
            f"Only one {noun} is in the selection: {best}, with a margin of "
            f"{margins[best]:.1f}%."
        ]
    else:
        sentences = [
            f"Highest margin: {best} ({margins[best]:.1f}%). Lowest: {worst} "
            f"({margins[worst]:.1f}%). Overall margin: {company_margin:.1f}%."
        ]

    under = table.index[table["status"] == "Underperforming"].tolist()
    over = table.index[table["status"] == "Outperforming"].tolist()
    thin = table.index[table["status"].str.startswith("Too few")].tolist()

    if under:
        sentences.append(
            f"Clearly below the overall margin (95% interval entirely below it): {', '.join(map(str, under))}."
        )
    else:
        sentences.append(f"No {noun} is clearly below the overall margin once uncertainty is allowed for.")

    if over:
        sentences.append(
            f"Clearly above the overall margin: {', '.join(map(str, over))}."
        )

    if thin:
        sentences.append(
            f"Too few {unit} to judge: {', '.join(map(str, thin))}."
        )

    gap = (table["sales_share_pct"] - table["profit_share_pct"]).dropna()

    if len(gap) > 1 and gap.max() >= 1:
        name = gap.idxmax()
        sentences.append(
            f"Largest gap between share of sales and share of profit: {name} "
            f"({table.loc[name, 'sales_share_pct']:.1f}% of sales, "
            f"{table.loc[name, 'profit_share_pct']:.1f}% of profit)."
        )

    return sentences


def margin_matrix(df, rows, columns):
    """
    Profit margin (sum(profit) / sum(sales) * 100) for every combination
    of two columns, as a table with ``rows`` down the side and ``columns``
    across the top. Combinations with no sales are NaN.
    """
    profit = df.pivot_table(index=rows, columns=columns, values="profit", aggfunc="sum")
    sales = df.pivot_table(index=rows, columns=columns, values="sales", aggfunc="sum")

    return profit / sales.where(sales > 0) * 100


GROUP_TABLE_COLUMNS = {
    "category": "Category",
    "total_sales": "Sales",
    "total_profit": "Profit",
    "profit_margin_pct": "Margin (%)",
    "ci_low": "Margin, 95% low (%)",
    "ci_high": "Margin, 95% high (%)",
    "status": "Status",
    "loss_making_share_pct": "Loss-making lines (%)",
    "sales_share_pct": "Share of sales (%)",
    "profit_share_pct": "Share of profit (%)",
    "orders": "Orders",
    "order_lines": "Order lines"
}


def format_group_table(table, index_label):
    """
    A ``group_overview`` table with friendly column names, a sensible
    column order and rounded numbers, ready to show on a page.
    """
    columns = [column for column in GROUP_TABLE_COLUMNS if column in table.columns]

    shown = table[columns].rename(columns=GROUP_TABLE_COLUMNS).round(1)
    shown.index.name = index_label

    return shown


# ----------------------------------------------------------------------
# Products
# ----------------------------------------------------------------------

MIN_PRODUCT_LINES = 5
MIN_LOSS_SHARE_PCT = 50


def product_lists(df, min_lines=MIN_PRODUCT_LINES, min_loss_share_pct=MIN_LOSS_SHARE_PCT):
    """
    Product-level results for the order lines in ``df``.

    Returns a dict:
      products      one row per product (see analysis.product_summary)
      consistent    products meeting the BRD definition of consistently
                    loss-making: negative total profit, at least
                    ``min_loss_share_pct`` percent of lines losing money,
                    and at least ``min_lines`` lines
      classified    all products with a recommendation column
      cutoffs       the margin and sales cut-offs used for the labels
      concentration how concentrated net product losses are (without the
                    cumulative series)
      assessed      number of products with at least ``min_lines`` lines

    Everything is computed on the selection passed in, so it changes with
    the dashboard filters; a narrow selection leaves fewer products with
    enough lines to be assessed.
    """
    products = product_summary(df)

    consistent = consistently_loss_making(
        products, min_lines=min_lines, min_loss_share_pct=min_loss_share_pct
    )

    classified, cutoffs = classify_products(
        products, min_lines=min_lines, min_loss_share_pct=min_loss_share_pct
    )

    concentration = {
        key: value
        for key, value in loss_concentration(products).items()
        if key != "cumulative_share"
    }

    return {
        "products": products,
        "consistent": consistent,
        "classified": classified,
        "cutoffs": cutoffs,
        "concentration": concentration,
        "assessed": int((products["order_lines"] >= min_lines).sum())
    }


PRODUCT_TABLE_COLUMNS = {
    "product_name": "Product",
    "category": "Category",
    "sub_category": "Sub-category",
    "order_lines": "Order lines",
    "total_sales": "Sales",
    "total_profit": "Profit",
    "profit_margin_pct": "Margin (%)",
    "average_discount": "Average discount (%)",
    "loss_line_share_pct": "Loss-making lines (%)",
    "recommendation": "Recommendation"
}


def format_product_table(table):
    """
    A product table with friendly names and rounded numbers. The average
    discount is shown as a percentage, and the index is labelled
    "Product ID".
    """
    columns = [column for column in PRODUCT_TABLE_COLUMNS if column in table.columns]

    shown = table[columns].copy()

    if "average_discount" in shown.columns:
        shown["average_discount"] = shown["average_discount"] * 100

    shown = shown.rename(columns=PRODUCT_TABLE_COLUMNS).round(1)
    shown.index.name = "Product ID"

    return shown


def csv_bytes(table):
    """A table as UTF-8 CSV bytes (index included), for a download button."""
    return table.to_csv(index=True).encode("utf-8")


# ----------------------------------------------------------------------
# Discounts
# ----------------------------------------------------------------------

DEFAULT_HIGH_DISCOUNT = 0.30


def discount_overview(df):
    """
    Discount and profitability results for the order lines in ``df``.

    Returns a dict:
      by_level          profit by exact discount level
      by_band           profit by business-friendly discount band
      threshold         the BRD deterioration threshold: the lowest level at
                        which total profit is negative and stays negative at
                        every higher level (None if there is none), plus
                        last_level_before, isolated_negative_levels and
                        threshold_band
      high_from         the threshold, or 30% when none exists, used to split
                        lines into low- and high-discount
      spearman, pearson correlation of discount with profit (coefficient,
                        interval, effect size)
      high_line_share_pct   share of lines at or above high_from
      high_loss_share_pct   share of all losses (profit < 0) that sit in them
      margin_high_pct, margin_low_pct   margin on each side of high_from
      by_subcategory    low- vs high-discount margin per sub-category

    Everything is computed on the selection passed in.
    """
    info = discount_threshold(df)
    threshold = info["threshold_level"]
    high_from = threshold if threshold is not None else DEFAULT_HIGH_DISCOUNT

    high = df["discount"] >= high_from

    all_losses = df.loc[df["profit"] < 0, "profit"].sum()
    high_losses = df.loc[high & (df["profit"] < 0), "profit"].sum()

    return {
        "by_level": profit_by_discount_level(df),
        "by_band": analyze_discount_bands(df),
        "threshold": info,
        "high_from": float(high_from),
        "spearman": correlation_with_ci(df["discount"], df["profit"], method="spearman"),
        "pearson": correlation_with_ci(df["discount"], df["profit"], method="pearson"),
        "high_line_share_pct": float(high.mean() * 100),
        "high_loss_share_pct": float(high_losses / all_losses * 100) if all_losses < 0 else np.nan,
        "margin_high_pct": profit_margin(df[high]) if high.any() else np.nan,
        "margin_low_pct": profit_margin(df[~high]) if (~high).any() else np.nan,
        "by_subcategory": discount_profit_by_group(df, "sub_category", high_discount_from=high_from)
    }


def describe_discounts(overview):
    """Plain-English sentences summarising a ``discount_overview``."""
    sentences = []

    rho = overview["spearman"]

    if np.isnan(rho["coefficient"]):
        sentences.append("There is not enough variation in discount in this selection to measure its link with profit.")
    else:
        direction = "negative" if rho["coefficient"] < 0 else "positive"
        sentences.append(
            f"Discount and profit have a {direction} relationship (Spearman {rho['coefficient']:.2f}, "
            f"95% interval {rho['ci_low']:.2f} to {rho['ci_high']:.2f}; {rho['effect_size']} effect)."
        )

    info = overview["threshold"]
    threshold = info["threshold_level"]
    high_from = overview["high_from"]

    if threshold is None:
        sentences.append(
            "No discount level in this selection has total profit that is negative and stays negative "
            "at every higher level, so there is no deterioration threshold. "
            f"Lines at {high_from:.0%} or more are still compared below, using 30% as a working split."
        )
    else:
        before = info["last_level_before"]

        text = f"Total profit is negative from {threshold:.0%} upward, at every level."

        if before is not None:
            text += f" The last level before that is {before:.0%}, so the tipping point lies between {before:.0%} and {threshold:.0%}."

        sentences.append(text)

    if overview["high_line_share_pct"] > 0 and not np.isnan(overview["high_loss_share_pct"]):
        sentences.append(
            f"Lines discounted {high_from:.0%} or more are {overview['high_line_share_pct']:.1f}% of lines "
            f"but hold {overview['high_loss_share_pct']:.1f}% of all losses. Their margin is "
            f"{overview['margin_high_pct']:.1f}% against {overview['margin_low_pct']:.1f}% for the rest."
            if not np.isnan(overview["margin_low_pct"])
            else f"Every line in this selection is discounted {high_from:.0%} or more."
        )
    elif overview["high_line_share_pct"] == 0:
        sentences.append(f"No line in this selection is discounted {high_from:.0%} or more.")

    sub = overview["by_subcategory"].dropna(subset=["margin_high_discount_pct", "margin_low_discount_pct"])

    if len(sub) > 0:
        worse = int((sub["margin_high_discount_pct"] < sub["margin_low_discount_pct"]).sum())
        largest = overview["by_subcategory"]["profit_high_discount"].idxmin()

        sentences.append(
            f"In {worse} of {len(sub)} sub-categories with both kinds of line, margin is lower on the "
            f"high-discount lines. The largest high-discount loss is in {largest}."
        )

    sentences.append(
        "This is association, not proof of cause: discounts may go to products that were already low-margin. "
        "The controlled estimate further down compares like with like."
    )

    return sentences


def controlled_discount_effect(df, min_clusters=10):
    """
    Margin change per +10 percentage points of discount, with and without
    controls for product mix (the Notebook 07 models, on the selection).

    Outcome: profit / sales for each line. Models, with standard errors
    clustered by customer:
      1  discount only
      2  + sub-category
      3  + sub-category, region, segment, ship mode

    Returns a DataFrame (one row per model: coefficient in margin points per
    +10 points of discount, its 95% interval, p-value, customers used), or
    None if the selection cannot support the models (no variation in
    discount, or fewer than ``min_clusters`` customers).
    """
    if df["discount"].nunique() < 2 or df["customer_id"].nunique() < min_clusters:
        return None

    data = df.assign(line_margin=df["profit"] / df["sales"])

    specs = [
        ("1. Discount only", []),
        ("2. + sub-category", ["sub_category"]),
        ("3. + sub-category, region, segment, ship mode", ["sub_category", "region", "segment", "ship_mode"])
    ]

    rows = []

    for label, controls in specs:
        controls = [c for c in controls if data[c].nunique() > 1]

        table, info = ols_robust(
            data, "line_margin", numeric=["discount"], categorical=controls, cluster="customer_id"
        )

        row = table.loc["discount"]

        rows.append(
            {
                "model": label,
                "margin_change_pp_per_10pp_discount": row["coef"] * 10,
                "ci_low": row["ci_low"] * 10,
                "ci_high": row["ci_high"] * 10,
                "p_value": row["p_value"],
                "customers": info["clusters"]
            }
        )

    return pd.DataFrame(rows).set_index("model")


DISCOUNT_LEVEL_COLUMNS = {
    "order_lines": "Order lines",
    "total_sales": "Sales",
    "total_profit": "Profit",
    "average_profit": "Average profit per line",
    "median_profit": "Median profit per line",
    "average_sales": "Average sales per line",
    "average_quantity": "Average quantity per line",
    "profit_margin_pct": "Margin (%)",
    "loss_making_share_pct": "Loss-making lines (%)"
}


def format_discount_levels(by_level):
    """Profit-by-level table with friendly names; the index shows e.g. '30%'."""
    columns = [c for c in DISCOUNT_LEVEL_COLUMNS if c in by_level.columns]

    shown = by_level[columns].rename(columns=DISCOUNT_LEVEL_COLUMNS).round(1)
    shown.index = [f"{level:.0%}" for level in by_level.index]
    shown.index.name = "Discount level"

    return shown


def format_discount_bands(by_band):
    """Profit-by-band table with friendly names, indexed by band."""
    columns = [c for c in DISCOUNT_LEVEL_COLUMNS if c in by_band.columns]

    shown = by_band.set_index("discount_band")[columns].rename(columns=DISCOUNT_LEVEL_COLUMNS).round(1)
    shown.index.name = "Discount band"

    return shown


def format_controlled_effect(effect):
    """Controlled-effect table with friendly names and readable p-values."""
    shown = effect.rename(
        columns={
            "margin_change_pp_per_10pp_discount": "Margin change per +10 points of discount (pp)",
            "ci_low": "95% low",
            "ci_high": "95% high",
            "p_value": "p-value",
            "customers": "Customers"
        }
    ).copy()

    shown["p-value"] = shown["p-value"].map("{:.2g}".format)

    return shown.round(2)


def describe_controlled_effect(effect):
    """
    One sentence comparing the discount-only estimate with the fully
    controlled one: does the relationship survive comparing like with like?
    """
    column = "margin_change_pp_per_10pp_discount"

    raw = effect.iloc[0][column]
    controlled = effect.iloc[-1][column]

    if raw == 0:
        return "The discount-only estimate is zero, so there is nothing to compare."

    change = (1 - controlled / raw) * 100

    verdict = (
        "most of the raw relationship survives, so it is not mainly a product-mix effect."
        if abs(change) < 25
        else "a substantial part of the raw relationship comes from product mix and the other controls."
    )

    interval = f"{effect.iloc[-1]['ci_low']:.1f} to {effect.iloc[-1]['ci_high']:.1f}"

    return (
        f"A 10-point deeper discount goes with {raw:.1f} points of margin on its own and "
        f"{controlled:.1f} points (95% interval {interval}) after comparing like with like on "
        f"sub-category, region, segment and ship mode. The estimate changed by about "
        f"{abs(change):.0f}%: {verdict}"
    )


# ----------------------------------------------------------------------
# Customers
# ----------------------------------------------------------------------

MIN_CUSTOMERS_FOR_STATUS = 30


def segment_overview(df, n_boot=500, seed=42, min_customers=MIN_CUSTOMERS_FOR_STATUS):
    """
    Customer segments (Consumer / Corporate / Home Office), judged per
    customer rather than per order line.

    Customers repeat, so order lines of one customer are not independent;
    uncertainty here comes from resampling CUSTOMERS. Returns (table,
    company_margin). The table is indexed by segment with customers,
    total_sales, total_profit, orders, sales_per_customer,
    mean_profit_per_customer and median_profit_per_customer (the mean with a
    95% interval, mean_ci_low and mean_ci_high), profit_margin_pct with a 95%
    interval (ci_low, ci_high), shares of sales and profit, and a status
    against the selection's overall margin. A segment with fewer than
    ``min_customers`` customers gets no intervals and the status "Too few
    customers to judge".
    """
    customers = customer_rfm(df).rename(
        columns={"monetary_sales": "sales", "monetary_profit": "profit"}
    )

    table = customers.groupby("segment").agg(
        customers=("sales", "size"),
        total_sales=("sales", "sum"),
        total_profit=("profit", "sum"),
        orders=("frequency", "sum"),
        sales_per_customer=("sales", "mean"),
        mean_profit_per_customer=("profit", "mean"),
        median_profit_per_customer=("profit", "median")
    )

    table["profit_margin_pct"] = table["total_profit"] / table["total_sales"] * 100
    table["sales_share_pct"] = table["total_sales"] / table["total_sales"].sum() * 100
    table["profit_share_pct"] = table["total_profit"] / table["total_profit"].sum() * 100

    margin_ci = bootstrap_margin_ci(customers, "segment", n_boot=n_boot, seed=seed)
    mean_ci = bootstrap_mean_ci(customers, "segment", "profit", n_boot=n_boot, seed=seed)

    table["ci_low"] = margin_ci["ci_low"]
    table["ci_high"] = margin_ci["ci_high"]
    table["mean_ci_low"] = mean_ci["ci_low"]
    table["mean_ci_high"] = mean_ci["ci_high"]

    company_margin = profit_margin(df)
    table["status"] = classify_margin_status(table, company_margin)

    thin = table["customers"] < min_customers
    table.loc[thin, ["ci_low", "ci_high", "mean_ci_low", "mean_ci_high"]] = np.nan
    table.loc[thin, "status"] = "Too few customers to judge"

    return table, company_margin


SEGMENT_TABLE_COLUMNS = {
    "customers": "Customers",
    "total_sales": "Sales",
    "total_profit": "Profit",
    "profit_margin_pct": "Margin (%)",
    "ci_low": "Margin, 95% low (%)",
    "ci_high": "Margin, 95% high (%)",
    "status": "Status",
    "mean_profit_per_customer": "Mean profit per customer",
    "mean_ci_low": "Mean, 95% low",
    "mean_ci_high": "Mean, 95% high",
    "median_profit_per_customer": "Median profit per customer",
    "sales_per_customer": "Sales per customer",
    "sales_share_pct": "Share of sales (%)",
    "profit_share_pct": "Share of profit (%)",
    "orders": "Orders"
}


def format_segment_table(table):
    """A ``segment_overview`` table with friendly names and rounded numbers."""
    columns = [c for c in SEGMENT_TABLE_COLUMNS if c in table.columns]

    shown = table[columns].rename(columns=SEGMENT_TABLE_COLUMNS).round(1)
    shown.index.name = "Segment"

    return shown


def segment_discount_response(df, high_from=DEFAULT_HIGH_DISCOUNT):
    """
    How segments use discounts, and whether profit moves with discount
    differently between them.

    Returns a dict:
      table        one row per segment: order_lines, average_discount_pct,
                   high_discount_share_pct (discount >= high_from), and the
                   Spearman correlation of discount with profit
                   (profit_rho, profit_ci_low, profit_ci_high) and with
                   quantity (quantity_rho)
      differences  pairwise tests of whether the discount-profit correlation
                   differs between segments (Fisher z, Holm-adjusted)
    """
    rows = []

    for name, part in df.groupby("segment"):
        profit = correlation_with_ci(part["discount"], part["profit"], method="spearman")
        quantity = correlation_with_ci(part["discount"], part["quantity"], method="spearman")

        rows.append(
            {
                "segment": name,
                "order_lines": len(part),
                "average_discount_pct": part["discount"].mean() * 100,
                "high_discount_share_pct": (part["discount"] >= high_from).mean() * 100,
                "profit_rho": profit["coefficient"],
                "profit_ci_low": profit["ci_low"],
                "profit_ci_high": profit["ci_high"],
                "quantity_rho": quantity["coefficient"]
            }
        )

    return {
        "table": pd.DataFrame(rows).set_index("segment"),
        "differences": compare_group_correlations(df, "segment", "discount", "profit")
    }


def describe_segment_discounts(response):
    """Sentences on how segments differ in discount use and response."""
    table = response["table"]
    differences = response["differences"]

    most = table["average_discount_pct"].idxmax()
    least = table["average_discount_pct"].idxmin()

    sentences = [
        f"{most} receives the highest average discount ({table.loc[most, 'average_discount_pct']:.1f}%) "
        f"and {least} the lowest ({table.loc[least, 'average_discount_pct']:.1f}%)."
    ]

    significant = differences[differences["significant"]] if len(differences) else differences

    if len(significant) == 0:
        sentences.append(
            "No pair of segments differs significantly in how profit moves with discount "
            "(Holm-adjusted), so there is no evidence for segment-specific discount rules here."
        )
    else:
        pairs = "; ".join(
            f"{row.group_1} vs {row.group_2} (difference {row.difference:+.2f})"
            for row in significant.itertuples()
        )
        small = (significant["difference"].abs() < 0.10).all()

        sentences.append(
            f"Segments differ significantly in how profit moves with discount: {pairs}."
            + (" Every difference is below 0.10 in correlation, which is small in practice." if small else "")
        )

    return sentences


# ----------------------------------------------------------------------
# Behavioural clusters
# ----------------------------------------------------------------------

CLUSTER_FEATURES = ["recency_days", "frequency", "monetary_sales", "monetary_profit"]

MIN_CUSTOMERS_FOR_CLUSTERS = 60

CLUSTER_ACTIONS = {
    "Champions": "protect with retention and loyalty offers; they combine high value and recent activity.",
    "High-value, lapsing": "make win-back a priority: high past value but a long time since the last order.",
    "Lapsed": "use low-cost reactivation campaigns; do not discount heavily to win them back.",
    "Low-value": "serve with low-cost, standard marketing; avoid discounts that erase the little margin they give.",
    "Loss-making": "review the discounts and products these customers buy; their average profit is negative.",
    "Core": "maintain standard engagement and watch for movement toward Champions or Lapsed."
}


def behavioural_clusters(
    df,
    reference_date,
    k_range=(3, 4, 5, 6),
    min_customers=MIN_CUSTOMERS_FOR_CLUSTERS,
    seed=42,
    n_stability=10
):
    """
    K-Means behavioural clusters on RFM features, as in Notebook 08.

    Recency is measured to ``reference_date`` (pass the same date for every
    selection so recency keeps its meaning when filters change). Features
    are log-transformed (signed log for profit) and standardised. The number
    of clusters is the k in ``k_range`` with the highest silhouette score
    among those whose smallest cluster holds at least 5% of customers.

    Returns None if there are fewer than ``min_customers`` customers (or no
    valid k), otherwise a dict with:
      customers   RFM table with cluster and cluster_name
      profile     one row per cluster name: size, shares, medians, margin
      z_means     cluster means in standardised units (rows by name)
      k, silhouette, k_table
      stability_mean, stability_min   adjusted Rand index across seeds
      pca         PC1, PC2, cluster_name per customer; explained_variance
      segment_mix cluster by segment (row percentages); cramers_v
    """
    from scipy.stats import chi2_contingency
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from sklearn.preprocessing import StandardScaler

    customers = customer_rfm(df, reference_date=reference_date)

    if len(customers) < min_customers:
        return None

    transformed = pd.DataFrame(
        {
            "recency_days": np.log1p(customers["recency_days"].clip(lower=0)),
            "frequency": np.log1p(customers["frequency"]),
            "monetary_sales": np.log1p(customers["monetary_sales"].clip(lower=0)),
            "monetary_profit": signed_log(customers["monetary_profit"])
        },
        index=customers.index
    )

    scaled = StandardScaler().fit_transform(transformed[CLUSTER_FEATURES])

    rows = []

    for k in k_range:
        if k >= len(scaled):
            continue

        model = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(scaled)
        sizes = np.bincount(model.labels_, minlength=k)

        rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(scaled, model.labels_)),
                "smallest_cluster_pct": float(sizes.min() / len(scaled) * 100)
            }
        )

    if not rows:
        return None

    k_table = pd.DataFrame(rows).set_index("k")

    eligible = k_table[k_table["smallest_cluster_pct"] >= 5]
    pool = eligible if len(eligible) else k_table
    k = int(pool["silhouette"].idxmax())

    final = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(scaled)
    labels = final.labels_

    customers = customers.copy()
    customers["cluster"] = labels

    z_by_id = pd.DataFrame(scaled, columns=CLUSTER_FEATURES, index=customers.index)
    z_means = z_by_id.groupby(labels).mean()
    mean_profit = customers.groupby("cluster")["monetary_profit"].mean()

    names = name_clusters(z_means, mean_profit)
    customers["cluster_name"] = customers["cluster"].map(names)

    z_means = z_means.rename(index=names)

    stability = [
        adjusted_rand_score(
            labels,
            KMeans(n_clusters=k, random_state=other, n_init=10).fit_predict(scaled)
        )
        for other in range(seed + 1, seed + 1 + n_stability)
    ]

    profile = customers.groupby("cluster_name").agg(
        customers=("frequency", "size"),
        median_recency_days=("recency_days", "median"),
        median_orders=("frequency", "median"),
        median_sales=("monetary_sales", "median"),
        median_profit=("monetary_profit", "median"),
        mean_profit=("monetary_profit", "mean"),
        total_sales=("monetary_sales", "sum"),
        total_profit=("monetary_profit", "sum")
    )

    profile["share_of_customers_pct"] = profile["customers"] / profile["customers"].sum() * 100
    profile["share_of_sales_pct"] = profile["total_sales"] / profile["total_sales"].sum() * 100
    profile["share_of_profit_pct"] = profile["total_profit"] / profile["total_profit"].sum() * 100
    profile["margin_pct"] = profile["total_profit"] / profile["total_sales"] * 100
    profile = profile.sort_values("total_profit", ascending=False)

    pca = PCA(n_components=2, random_state=seed)
    components = pca.fit_transform(scaled)

    points = pd.DataFrame(
        {"PC1": components[:, 0], "PC2": components[:, 1], "cluster_name": customers["cluster_name"].to_numpy()},
        index=customers.index
    )

    counts = pd.crosstab(customers["cluster_name"], customers["segment"])
    mix = counts.div(counts.sum(axis=1), axis=0) * 100

    if min(counts.shape) < 2:
        cramers_v = np.nan
    else:
        chi2 = chi2_contingency(counts)[0]
        cramers_v = float(np.sqrt(chi2 / (counts.to_numpy().sum() * (min(counts.shape) - 1))))

    return {
        "customers": customers,
        "profile": profile,
        "z_means": z_means,
        "k": k,
        "silhouette": float(k_table.loc[k, "silhouette"]),
        "k_table": k_table,
        "stability_mean": float(np.mean(stability)),
        "stability_min": float(np.min(stability)),
        "pca": points,
        "explained_variance": tuple(float(v) for v in pca.explained_variance_ratio_),
        "segment_mix": mix,
        "cramers_v": cramers_v
    }


def cluster_actions(profile):
    """One suggested action per cluster, matched on the cluster's base name."""
    actions = []

    for name in profile.index:
        base = name.split(" (cluster")[0]
        actions.append(f"{name}: {CLUSTER_ACTIONS.get(base, 'review manually.')}")

    return actions


def describe_structure(result):
    """Sentence on how much real structure the clustering found."""
    silhouette = result["silhouette"]

    strength = "weak" if silhouette < 0.25 else "moderate" if silhouette < 0.5 else "strong"

    stable = result["stability_mean"] >= 0.8

    return (
        f"The clustering found {result['k']} groups with {strength} structure "
        f"(silhouette {silhouette:.2f}); the grouping is "
        + ("stable" if stable else "not very stable")
        + f" across random starts (average agreement {result['stability_mean']:.2f}). "
        + (
            "Treat the clusters as a convenient partition rather than natural groups."
            if strength == "weak" or not stable
            else "The groups are reasonably well separated."
        )
    )


CLUSTER_PROFILE_COLUMNS = {
    "customers": "Customers",
    "share_of_customers_pct": "Share of customers (%)",
    "share_of_sales_pct": "Share of sales (%)",
    "share_of_profit_pct": "Share of profit (%)",
    "median_recency_days": "Median days since last order",
    "median_orders": "Median orders",
    "median_sales": "Median sales",
    "median_profit": "Median profit",
    "mean_profit": "Mean profit",
    "margin_pct": "Margin (%)"
}


def format_cluster_profile(profile):
    """A cluster profile with friendly names and rounded numbers."""
    columns = [c for c in CLUSTER_PROFILE_COLUMNS if c in profile.columns]

    shown = profile[columns].rename(columns=CLUSTER_PROFILE_COLUMNS).round(1)
    shown.index.name = "Cluster"

    return shown


# ----------------------------------------------------------------------
# Shipping
# ----------------------------------------------------------------------

MIN_ORDERS_FOR_STATUS = 30


def shipping_overview(df, n_boot=500, seed=42, min_orders=MIN_ORDERS_FOR_STATUS):
    """
    Shipping results at ORDER level (ship mode and days to ship belong to
    the order, so the lines of one order are not independent observations).

    Returns a dict:
      orders          one row per order (analysis.order_table)
      company_margin  margin of the selection
      by_mode         one row per ship mode: orders, shares, sales, profit,
                      profit_margin_pct with a 95% interval from resampling
                      orders (ci_low, ci_high), loss_making_orders_pct,
                      average_days_to_ship, average_discount, and a status
                      against the selection's margin. A mode with fewer than
                      ``min_orders`` orders gets no interval and the status
                      "Too few orders to judge".
      service         Standard Class against every other mode combined
                      ("expedited": a working definition), with intervals
      days_by_mode    orders by ship mode and days to ship
      mode_days       how strongly ship mode determines days to ship
                      (Kruskal-Wallis effect size), or None with one mode
      speed_profit    Spearman correlation of days to ship with profit, for
                      all orders and within each mode
      regional_days   mean days to ship by region with a 95% interval
      regional_effect Kruskal-Wallis effect size for days to ship by
                      region, or None with one region
    """
    orders = order_table(df)

    company_margin = profit_margin(orders)

    by_mode = orders.groupby("ship_mode").agg(
        orders=("profit", "size"),
        total_sales=("sales", "sum"),
        total_profit=("profit", "sum"),
        median_profit_per_order=("profit", "median"),
        loss_making_orders_pct=("is_loss_making_order", lambda s: s.mean() * 100),
        average_days_to_ship=("days_to_ship", "mean"),
        average_discount=("average_discount", "mean")
    )

    by_mode["profit_margin_pct"] = by_mode["total_profit"] / by_mode["total_sales"] * 100
    by_mode["share_of_orders_pct"] = by_mode["orders"] / by_mode["orders"].sum() * 100
    by_mode["sales_share_pct"] = by_mode["total_sales"] / by_mode["total_sales"].sum() * 100
    by_mode["profit_share_pct"] = by_mode["total_profit"] / by_mode["total_profit"].sum() * 100

    intervals = bootstrap_margin_ci(orders, "ship_mode", n_boot=n_boot, seed=seed)
    by_mode["ci_low"] = intervals["ci_low"]
    by_mode["ci_high"] = intervals["ci_high"]
    by_mode["status"] = classify_margin_status(by_mode, company_margin)

    thin = by_mode["orders"] < min_orders
    by_mode.loc[thin, ["ci_low", "ci_high"]] = np.nan
    by_mode.loc[thin, "status"] = "Too few orders to judge"

    by_mode = by_mode.sort_values("average_days_to_ship")

    service_orders = orders.assign(
        service=np.where(orders["ship_mode"] == "Standard Class", "Standard Class", "Expedited (all other modes)")
    )

    service = service_orders.groupby("service").agg(
        orders=("profit", "size"),
        total_sales=("sales", "sum"),
        total_profit=("profit", "sum")
    )
    service["profit_margin_pct"] = service["total_profit"] / service["total_sales"] * 100

    service_intervals = bootstrap_margin_ci(service_orders, "service", n_boot=n_boot, seed=seed)
    service["ci_low"] = service_intervals["ci_low"]
    service["ci_high"] = service_intervals["ci_high"]

    service.loc[service["orders"] < min_orders, ["ci_low", "ci_high"]] = np.nan

    days_by_mode = pd.crosstab(orders["ship_mode"], orders["days_to_ship"]).loc[by_mode.index]

    mode_days = (
        kruskal_effect(orders, "ship_mode", value="days_to_ship")
        if orders["ship_mode"].nunique() > 1 else None
    )

    rows = [
        {"scope": "All orders", **correlation_with_ci(orders["days_to_ship"], orders["profit"])}
    ]

    for mode in by_mode.index:
        part = orders[orders["ship_mode"] == mode]
        rows.append({"scope": f"Within {mode}", **correlation_with_ci(part["days_to_ship"], part["profit"])})

    speed_profit = pd.DataFrame(rows).set_index("scope")

    regional_days = bootstrap_mean_ci(orders, "region", "days_to_ship", n_boot=n_boot, seed=seed)

    regional_effect = (
        kruskal_effect(orders, "region", value="days_to_ship")
        if orders["region"].nunique() > 1 else None
    )

    return {
        "orders": orders,
        "company_margin": company_margin,
        "by_mode": by_mode,
        "service": service,
        "days_by_mode": days_by_mode,
        "mode_days": mode_days,
        "speed_profit": speed_profit,
        "regional_days": regional_days,
        "regional_effect": regional_effect
    }


def describe_shipping(overview):
    """Plain-English sentences summarising a ``shipping_overview``."""
    by_mode = overview["by_mode"]
    sentences = []

    days = by_mode["average_days_to_ship"]

    if len(by_mode) > 1:
        fastest, slowest = days.idxmin(), days.idxmax()
        sentences.append(
            f"{fastest} is the fastest mode ({days[fastest]:.1f} days on average to ship) and "
            f"{slowest} the slowest ({days[slowest]:.1f}). "
            f"{by_mode['share_of_orders_pct'].idxmax()} carries the most orders "
            f"({by_mode['share_of_orders_pct'].max():.1f}%)."
        )

    sentences += describe_groups(
        by_mode, overview["company_margin"], noun="ship mode", unit="orders"
    )

    service = overview["service"]

    if {"Standard Class", "Expedited (all other modes)"} <= set(service.index):
        standard = service.loc["Standard Class"]
        expedited = service.loc["Expedited (all other modes)"]

        intervals_known = not np.isnan([standard["ci_low"], standard["ci_high"], expedited["ci_low"], expedited["ci_high"]]).any()

        if intervals_known:
            overlap = not (
                expedited["ci_high"] < standard["ci_low"] or expedited["ci_low"] > standard["ci_high"]
            )
            ending = "the intervals overlap, so there is no clear margin difference." if overlap else "the intervals do not overlap."
        else:
            ending = "one side has too few orders for an interval."

        sentences.append(
            f"Expedited modes earn a margin of {expedited['profit_margin_pct']:.1f}% against "
            f"{standard['profit_margin_pct']:.1f}% for Standard Class; {ending}"
        )

    speed = overview["speed_profit"]
    overall = speed.loc["All orders"]

    if not np.isnan(overall["coefficient"]):
        within = speed.drop(index="All orders").dropna(subset=["coefficient"])

        text = (
            f"Days to ship has a {overall['effect_size']} relationship with profit across orders "
            f"(Spearman {overall['coefficient']:.2f}, 95% interval {overall['ci_low']:.2f} to {overall['ci_high']:.2f})."
        )

        if len(within):
            strongest = within["coefficient"].abs().idxmax()
            text += (
                f" Within modes, the strongest relationship is {within.loc[strongest, 'coefficient']:.2f} "
                f"({strongest.replace('Within ', '')})."
            )

        sentences.append(text)

    if overview["mode_days"] is not None:
        sentences.append(
            f"Ship mode largely determines days to ship ({overview['mode_days']['effect_size']} effect), "
            "so the overall speed result mixes speed and mode; the within-mode figures separate them."
        )

    return sentences


SHIPPING_TABLE_COLUMNS = {
    "orders": "Orders",
    "share_of_orders_pct": "Share of orders (%)",
    "average_days_to_ship": "Average days to ship",
    "total_sales": "Sales",
    "total_profit": "Profit",
    "profit_margin_pct": "Margin (%)",
    "ci_low": "Margin, 95% low (%)",
    "ci_high": "Margin, 95% high (%)",
    "status": "Status",
    "loss_making_orders_pct": "Loss-making orders (%)",
    "median_profit_per_order": "Median profit per order",
    "average_discount": "Average discount"
}


def format_shipping_table(table, index_label="Ship mode"):
    """A shipping table with friendly names and rounded numbers."""
    columns = [c for c in SHIPPING_TABLE_COLUMNS if c in table.columns]

    shown = table[columns].copy()

    if "average_discount" in shown.columns:
        shown["average_discount"] = shown["average_discount"] * 100
        shown = shown.rename(columns={"average_discount": "average_discount_pct"})
        shown = shown.rename(columns=SHIPPING_TABLE_COLUMNS | {"average_discount_pct": "Average discount (%)"})
    else:
        shown = shown.rename(columns=SHIPPING_TABLE_COLUMNS)

    shown = shown.round(1)
    shown.index.name = index_label

    return shown


# ----------------------------------------------------------------------
# Trends and seasonality
# ----------------------------------------------------------------------

def trend_overview(
    df,
    data_first_order,
    data_last_order,
    n_perm=2000,
    n_boot=1000,
    seed=42
):
    """
    Monthly trends, seasonality, underlying growth and drivers for ``df``.

    Months covered only partly by the FULL dataset (judged from its first
    and last order dates, ``data_first_order`` and ``data_last_order``) are
    left out, so a filter cannot make a normal month look partial. The span
    is also cut to the calendar years present in ``df``.

    Parts that cannot be computed reliably are returned as None, with the
    reason in ``notes``:
      - seasonality needs at least two complete calendar years and no month
        without orders;
      - growth and the decomposition need at least 24 months, no month
        without orders, and positive sales every month;
      - drivers need at least two complete calendar years.

    Returns a dict: monthly, yearly, yoy, empty_months, complete_years,
    notes, seasonality, growth, decomposition, drivers.
    """
    empty = {
        "monthly": pd.DataFrame(), "yearly": pd.DataFrame(), "yoy": pd.DataFrame(),
        "empty_months": 0, "complete_years": [],
        "notes": ["No orders fall in the complete months of the selection."],
        "seasonality": None, "growth": None, "decomposition": None, "drivers": None
    }

    if len(df) == 0:
        return empty

    first = pd.Timestamp(data_first_order)
    last = pd.Timestamp(data_last_order)

    start = first.to_period("M").to_timestamp()
    end = last.to_period("M").to_timestamp()

    if first.day > 7:
        start = start + pd.offsets.MonthBegin(1)

    if last.day < last.days_in_month - 7:
        end = end - pd.offsets.MonthBegin(1)

    years = df["order_date"].dt.year
    start = max(start, pd.Timestamp(year=int(years.min()), month=1, day=1))
    end = min(end, pd.Timestamp(year=int(years.max()), month=12, day=1))

    month_start = df["order_date"].dt.to_period("M").dt.to_timestamp()
    in_range = df[(month_start >= start) & (month_start <= end)]

    if len(in_range) == 0:
        return empty

    notes = []

    full_range = pd.date_range(start, end, freq="MS")

    monthly = monthly_summary(in_range).reindex(full_range)

    for column in ["orders", "order_lines", "customers", "sales", "profit"]:
        monthly[column] = monthly[column].fillna(0)

    positive_sales = monthly["sales"].where(monthly["sales"] > 0)
    monthly["profit_margin_pct"] = monthly["profit"] / positive_sales * 100
    monthly.index.name = "month"

    empty_months = int((monthly["orders"] == 0).sum())

    per_year = monthly.groupby(monthly.index.year).size()
    complete_years = [int(year) for year in per_year.index[per_year == 12]]

    yearly = (
        monthly[monthly.index.year.isin(complete_years)]
        .groupby(lambda month: month.year)
        .agg(orders=("orders", "sum"), sales=("sales", "sum"), profit=("profit", "sum"))
    )

    if len(yearly):
        yearly["profit_margin_pct"] = yearly["profit"] / yearly["sales"] * 100

        for column in ["orders", "sales", "profit"]:
            yearly[f"{column}_change_pct"] = yearly[column].pct_change() * 100

        yearly["margin_change_pp"] = yearly["profit_margin_pct"].diff()

    yoy = year_over_year(monthly, columns=("orders", "sales", "profit", "profit_margin_pct"))

    if empty_months:
        notes.append(
            f"{empty_months} month(s) in this selection have no orders, so seasonality and growth "
            "are not estimated. Widen the filters or choose consecutive years."
        )

    seasonality = None

    if not empty_months and len(complete_years) >= 2:
        data = monthly[monthly.index.year.isin(complete_years)]

        seasonality = {
            "index_orders": seasonal_index(data, "orders"),
            "index_sales": seasonal_index(data, "sales"),
            "tests": pd.DataFrame(
                {
                    "orders": seasonality_test(data, "orders", n_perm=n_perm, seed=seed),
                    "sales": seasonality_test(data, "sales", n_perm=n_perm, seed=seed)
                }
            ).T,
            "consistency": pd.DataFrame(
                {
                    "orders": seasonal_consistency(data, "orders")["spearman_with_other_years"],
                    "sales": seasonal_consistency(data, "sales")["spearman_with_other_years"]
                }
            )
        }
    elif not empty_months:
        notes.append("Seasonality needs at least two complete calendar years in the selection.")

    growth = None
    decomposition = None

    enough = len(monthly) >= 24 and not empty_months and (monthly["sales"] > 0).all()

    if enough:
        rows = []

        for label, column, log, unit in [
            ("Orders", "orders", True, "% per year (compound)"),
            ("Sales", "sales", True, "% per year (compound)"),
            ("Profit", "profit", False, "currency per year"),
            ("Profit margin", "profit_margin_pct", False, "percentage points per year")
        ]:
            result = trend_growth(monthly, column, log=log, n_boot=n_boot, seed=seed)

            key = "annual_growth_pct" if log else "annual_change"
            low, high = result[f"{key}_ci_low"], result[f"{key}_ci_high"]

            rows.append(
                {
                    "measure": label,
                    "unit": unit,
                    "estimate": result[key],
                    "ci_low": low,
                    "ci_high": high,
                    "trend": "none detected" if low <= 0 <= high else "rising" if low > 0 else "falling"
                }
            )

        growth = pd.DataFrame(rows).set_index("measure")

        decomposition = {
            "orders": decompose_monthly(monthly, "orders"),
            "sales": decompose_monthly(monthly, "sales"),
            "profit": decompose_monthly(monthly, "profit", model="additive")
        }
    elif not empty_months:
        notes.append("Growth needs at least 24 months with positive sales in every month.")

    drivers = None

    if len(complete_years) >= 2:
        year_a, year_b = complete_years[0], complete_years[-1]

        drivers = {
            "year_a": year_a,
            "year_b": year_b,
            "tables": {
                label: profit_change_decomposition(in_range, column, year_a, year_b)
                for label, column in [("Category", "category"), ("Region", "region"), ("Customer segment", "segment")]
            }
        }

    return {
        "monthly": monthly,
        "yearly": yearly,
        "yoy": yoy,
        "empty_months": empty_months,
        "complete_years": complete_years,
        "notes": notes,
        "seasonality": seasonality,
        "growth": growth,
        "decomposition": decomposition,
        "drivers": drivers
    }


def describe_trends(overview):
    """Plain-English sentences summarising a ``trend_overview``."""
    sentences = []

    monthly = overview["monthly"]

    if len(monthly) == 0:
        return list(overview["notes"])

    sentences.append(
        f"{len(monthly)} complete months from {monthly.index.min():%b %Y} to {monthly.index.max():%b %Y}."
    )

    yearly = overview["yearly"]

    if len(yearly) >= 2:
        first, last = yearly.index[0], yearly.index[-1]
        sentences.append(
            f"Calendar years {first} to {last}: sales went from {yearly['sales'].iloc[0]:,.0f} to "
            f"{yearly['sales'].iloc[-1]:,.0f}, profit from {yearly['profit'].iloc[0]:,.0f} to "
            f"{yearly['profit'].iloc[-1]:,.0f}, and margin from {yearly['profit_margin_pct'].iloc[0]:.1f}% to "
            f"{yearly['profit_margin_pct'].iloc[-1]:.1f}%."
        )

    seasonality = overview["seasonality"]

    if seasonality is not None:
        for label, index_key in [("Orders", "index_orders"), ("Sales", "index_sales")]:
            row = seasonality["tests"].loc[label.lower()]
            consistency = seasonality["consistency"][label.lower()].mean()
            table = seasonality[index_key]
            peak, trough = int(table["index"].idxmax()), int(table["index"].idxmin())

            names = {m: pd.Timestamp(2000, m, 1).strftime("%b") for m in (peak, trough)}

            if row["p_value"] < 0.05 and consistency >= 0.5:
                sentences.append(
                    f"{label} show a dependable seasonal pattern (permutation p = {row['p_value']:.3f}, "
                    f"year-to-year consistency {consistency:.2f}): strongest in {names[peak]}, weakest in {names[trough]}."
                )
            elif row["p_value"] < 0.05:
                sentences.append(
                    f"{label}: a pattern is statistically detectable (p = {row['p_value']:.3f}) but does not "
                    f"repeat reliably between years (consistency {consistency:.2f}), so it is not treated as dependable."
                )
            else:
                sentences.append(
                    f"{label}: no seasonal pattern distinguishable from chance (p = {row['p_value']:.3f})."
                )

    growth = overview["growth"]

    if growth is not None:
        parts = []

        for name, row in growth.iterrows():
            verdict = "no trend detected" if row["trend"] == "none detected" else row["trend"]
            parts.append(
                f"{name.lower()} {row['estimate']:+.1f} {row['unit']} "
                f"(95% interval {row['ci_low']:+.1f} to {row['ci_high']:+.1f}; {verdict})"
            )

        sentences.append("Underlying trend with seasonality held fixed: " + "; ".join(parts) + ".")

    drivers = overview["drivers"]

    if drivers is not None:
        tables = drivers["tables"]
        total = tables["Category"].loc["TOTAL", "change"]

        sentences.append(
            f"Profit changed by {total:,.0f} between {drivers['year_a']} and {drivers['year_b']}. Largest fall by "
            f"category: {tables['Category'].drop(index='TOTAL')['change'].idxmin()}; by region: "
            f"{tables['Region'].drop(index='TOTAL')['change'].idxmin()}."
        )

    sentences += overview["notes"]

    return sentences


def format_growth_table(growth):
    """The underlying-growth table with friendly names and rounded numbers."""
    shown = growth.rename(
        columns={
            "unit": "Unit",
            "estimate": "Estimate",
            "ci_low": "95% low",
            "ci_high": "95% high",
            "trend": "Trend"
        }
    ).round(2)

    shown.index.name = "Measure"

    return shown


def format_yearly_table(yearly):
    """Yearly totals with friendly names and rounded numbers."""
    shown = yearly.rename(
        columns={
            "orders": "Orders",
            "sales": "Sales",
            "profit": "Profit",
            "profit_margin_pct": "Margin (%)",
            "orders_change_pct": "Orders change (%)",
            "sales_change_pct": "Sales change (%)",
            "profit_change_pct": "Profit change (%)",
            "margin_change_pp": "Margin change (pp)"
        }
    ).round(1)

    shown.index.name = "Year"

    return shown


# ----------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------

ALPHA = 0.05

STAT_GROUPINGS = {
    "Region": "region",
    "Customer segment": "segment",
    "Ship mode": "ship_mode",
    "Category": "category"
}


def _meaningful(effect_size):
    """'Yes' for a medium or large effect, otherwise 'Small or negligible'."""
    label = str(effect_size).split(" ")[0]

    return "Yes" if label in ("medium", "large") else "Small or negligible"


def statistics_overview(df, alpha=ALPHA):
    """
    The Notebook 07 hypothesis tests, run on the selection ``df``.

    Tests (each skipped, with a note, if the selection cannot support it):
      Discount vs profit            Spearman correlation across order lines
      Region / Customer segment /   Kruskal-Wallis on profit per line, with
      Ship mode / Category          epsilon-squared and Dunn's post-hoc
      Shipping time vs profit       Spearman across orders
      Discount after controls       OLS on line margin with sub-category,
                                    region, segment and ship-mode controls,
                                    standard errors clustered by customer

    Returns a dict:
      summary     one row per test: test, statistic, p_value, effect_size,
                  p_adjusted_holm (Holm correction across the rows),
                  decision at ``alpha`` and practically_meaningful
      dunn        post-hoc tables by grouping label
      robustness  the grouping tests repeated on the natural unit (orders
                  for region and ship mode, customers for segment), with
                  whether the conclusion matches the line-level one
      controlled  discount effect by model (controlled_discount_effect),
                  or None
      partial     partial Spearman of discount with profit after controls,
                  or None
      notes       tests that were skipped and why
    """
    rows = []
    notes = []

    def add(question, test, statistic, p_value, effect_size):
        if p_value is not None and not np.isnan(p_value):
            rows.append(
                {
                    "question": question, "test": test, "statistic": statistic,
                    "p_value": float(p_value), "effect_size": effect_size
                }
            )

    discount = correlation_with_ci(df["discount"], df["profit"], method="spearman")

    if np.isnan(discount["coefficient"]):
        notes.append("Discount vs profit: not enough variation in discount in this selection.")
    else:
        add("Discount vs profit", "Spearman", f"rho = {discount['coefficient']:.3f}",
            discount["p_value"], discount["effect_size"])

    dunn = {}
    line_results = {}

    for label, column in STAT_GROUPINGS.items():
        if df[column].nunique() < 2:
            notes.append(f"{label}: only one group in this selection, so there is nothing to compare.")
            continue

        result = kruskal_effect(df, column, value="profit")
        line_results[label] = result

        add(f"{label}: profit differs", "Kruskal-Wallis", f"H = {result['statistic']:.1f}",
            result["p_value"], result["effect_size"])

        dunn[label] = dunn_posthoc(df, column, value="profit", adjust="holm")

    orders = order_table(df)

    customers = df.groupby("customer_id").agg(segment=("segment", "first"), profit=("profit", "sum"))

    robustness_rows = []

    for label, table, column in [
        ("Region", orders, "region"),
        ("Ship mode", orders, "ship_mode"),
        ("Customer segment", customers, "segment")
    ]:
        if label not in line_results or table[column].nunique() < 2:
            continue

        unit = kruskal_effect(table, column, value="profit")
        line = line_results[label]

        robustness_rows.append(
            {
                "test": f"{label} ({'customers' if table is customers else 'orders'})",
                "statistic": unit["statistic"],
                "p_value": unit["p_value"],
                "epsilon_squared": unit["epsilon_squared"],
                "effect_size": unit["effect_size"],
                "same_conclusion_as_line_level": (unit["p_value"] < alpha) == (line["p_value"] < alpha)
            }
        )

    robustness = pd.DataFrame(robustness_rows).set_index("test") if robustness_rows else pd.DataFrame()

    ship = correlation_with_ci(orders["days_to_ship"], orders["profit"], method="spearman")

    if np.isnan(ship["coefficient"]):
        notes.append("Shipping time vs profit: not enough variation in days to ship in this selection.")
    else:
        add("Shipping time vs profit (orders)", "Spearman", f"rho = {ship['coefficient']:.3f}",
            ship["p_value"], ship["effect_size"])

    controlled = controlled_discount_effect(df)
    partial = None

    if controlled is None:
        notes.append(
            "Discount after controls: needs variation in discount and at least 10 customers in the selection."
        )
    else:
        controls = [c for c in ["sub_category", "region", "segment", "ship_mode"] if df[c].nunique() > 1]

        partial = partial_spearman(df, "discount", "profit", controls) if controls else None

        final = controlled.iloc[-1]

        add(
            "Discount after controls (margin)", "OLS, clustered SE",
            f"{final['margin_change_pp_per_10pp_discount']:.1f} pp per +10 pp discount",
            final["p_value"],
            f"{partial['effect_size']} (partial Spearman)" if partial is not None else "n/a"
        )

    summary = pd.DataFrame(rows).set_index("question") if rows else pd.DataFrame(
        columns=["test", "statistic", "p_value", "effect_size"]
    )

    if len(summary):
        summary["p_adjusted_holm"] = holm_adjust(summary["p_value"])
        summary["decision"] = np.where(summary["p_adjusted_holm"] < alpha, "Reject H0", "Fail to reject H0")
        summary["practically_meaningful"] = summary["effect_size"].map(_meaningful)

    return {
        "summary": summary,
        "dunn": dunn,
        "robustness": robustness,
        "controlled": controlled,
        "partial": partial,
        "notes": notes
    }


def describe_statistics(overview):
    """Plain-English sentences summarising a ``statistics_overview``."""
    summary = overview["summary"]
    sentences = []

    if len(summary) == 0:
        return list(overview["notes"]) or ["No test could be run on this selection."]

    significant = summary[summary["decision"] == "Reject H0"]
    not_significant = summary[summary["decision"] != "Reject H0"]

    sentences.append(
        f"{len(significant)} of {len(summary)} tests are significant after Holm correction: "
        + (", ".join(significant.index) or "none")
        + "."
    )

    small = significant[significant["practically_meaningful"] == "Small or negligible"]

    if len(small):
        sentences.append(
            "Significant but small or negligible in size, so not worth acting on by themselves: "
            + ", ".join(small.index)
            + ". With this many order lines, almost any difference is detectable."
        )

    if len(not_significant):
        sentences.append(
            "Not significant: " + ", ".join(not_significant.index) + ". This means the data cannot detect a "
            "difference, not that there is none."
        )

    for label, table in overview["dunn"].items():
        pairs = table[table["significant"]]

        if len(pairs) and f"{label}: profit differs" in significant.index:
            sentences.append(
                f"{label}, pairs that differ (Dunn, Holm-adjusted): "
                + "; ".join(f"{r.group_1} vs {r.group_2}" for r in pairs.itertuples())
                + "."
            )

    robustness = overview["robustness"]

    if len(robustness):
        different = robustness.index[~robustness["same_conclusion_as_line_level"]].tolist()

        sentences.append(
            "Repeating the group tests on orders or customers (which removes the repeated-lines problem) "
            + (
                "gives the same conclusions."
                if not different
                else "changes the conclusion for: " + ", ".join(different) + ", so the line-level result there should be treated with caution."
            )
        )

    if overview["controlled"] is not None:
        sentences.append(describe_controlled_effect(overview["controlled"]))

    sentences += overview["notes"]

    return sentences


def format_statistics_summary(summary):
    """The summary table with friendly names and readable p-values."""
    shown = summary.rename(
        columns={
            "test": "Test",
            "statistic": "Statistic",
            "p_value": "p-value",
            "p_adjusted_holm": "p-value (Holm-adjusted)",
            "effect_size": "Effect size",
            "decision": "Decision at 5%",
            "practically_meaningful": "Practically meaningful"
        }
    ).copy()

    for column in ["p-value", "p-value (Holm-adjusted)"]:
        if column in shown.columns:
            shown[column] = shown[column].map("{:.2g}".format)

    shown.index.name = "Question"

    return shown
