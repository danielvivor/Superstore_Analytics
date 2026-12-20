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
    classify_margin_status,
    classify_products,
    consistently_loss_making,
    correlation_with_ci,
    discount_profit_by_group,
    discount_threshold,
    loss_concentration,
    ols_robust,
    product_summary,
    profit_by_discount_level,
    profit_margin,
    summarise_by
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


def describe_groups(table, company_margin, noun="region"):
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
    thin = table.index[table["status"] == "Too few lines to judge"].tolist()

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
            f"Too few order lines to judge: {', '.join(map(str, thin))}."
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
