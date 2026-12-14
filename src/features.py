"""
features.py

History features for the machine-learning notebooks.

Every feature for an order line uses only orders dated STRICTLY BEFORE that
line's order date. Orders on the same date are excluded, because the order
in which same-day orders were placed is not recorded. The features are
therefore available when the order is placed and cannot leak the outcome.

Two groups are kept apart on purpose:

HISTORY_FEATURES_NO_PROFIT
    Counts, sales, discount and recency. They use no profit information, so
    they comply with BRD R-ML-06 as originally written.

HISTORY_FEATURES_PROFIT
    Past margin and past loss share. They are derived from profit, but only
    from earlier orders. Using them needs the BRD wording to allow profit
    from strictly earlier orders.

A first-time product or customer has no history; those values are NaN.
"""

import numpy as np
import pandas as pd

HISTORY_FEATURES_NO_PROFIT = [
    "prior_product_lines",
    "prior_product_avg_discount",
    "prior_customer_orders",
    "prior_customer_sales",
    "prior_customer_avg_discount",
    "days_since_last_order"
]

HISTORY_FEATURES_PROFIT = [
    "prior_product_margin",
    "prior_product_loss_share",
    "prior_customer_margin"
]


def _strictly_prior(daily, key, columns):
    """
    Add ``prior_<column>`` to a table with one row per (key, date): the
    total of each column over all EARLIER dates for the same key.

    Cumulative total minus the current date's own value, so the current
    date never contributes to its own history.
    """
    daily = daily.sort_values([key, "date"]).reset_index(drop=True)

    for column in columns:
        daily[f"prior_{column}"] = (
            daily.groupby(key)[column].cumsum() - daily[column]
        )

    return daily


def add_history_features(
    df,
    product_key="product_id",
    customer_key="customer_id",
    date_col="order_date"
):
    """
    Return a copy of ``df`` with history features (see module docstring).

    Added columns: prior_product_lines, prior_product_avg_discount,
    prior_product_margin, prior_product_loss_share, prior_customer_orders,
    prior_customer_sales, prior_customer_avg_discount, prior_customer_margin,
    days_since_last_order.

    Margins are sum(profit) / sum(sales) over the earlier lines, never an
    average of line margins. ``product_key`` falls back to product_name when
    the column is missing.
    """
    out = df.copy()

    if product_key not in out.columns:
        product_key = "product_name"

    out["_date"] = out[date_col]
    out["_loss"] = (out["profit"] < 0).astype(int)

    # ---- product history -------------------------------------------------
    product_daily = (
        out.groupby([product_key, "_date"])
        .agg(
            lines=("sales", "size"),
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            discount_sum=("discount", "sum"),
            loss_lines=("_loss", "sum")
        )
        .reset_index()
        .rename(columns={"_date": "date"})
    )

    product_daily = _strictly_prior(
        product_daily, product_key,
        ["lines", "sales", "profit", "discount_sum", "loss_lines"]
    )

    product_daily["prior_product_lines"] = product_daily["prior_lines"]
    has_lines = product_daily["prior_lines"] > 0
    has_sales = product_daily["prior_sales"] > 0

    product_daily["prior_product_avg_discount"] = np.where(
        has_lines, product_daily["prior_discount_sum"] / product_daily["prior_lines"], np.nan
    )
    product_daily["prior_product_margin"] = np.where(
        has_sales, product_daily["prior_profit"] / product_daily["prior_sales"], np.nan
    )
    product_daily["prior_product_loss_share"] = np.where(
        has_lines, product_daily["prior_loss_lines"] / product_daily["prior_lines"], np.nan
    )

    product_columns = [
        "prior_product_lines", "prior_product_avg_discount",
        "prior_product_margin", "prior_product_loss_share"
    ]

    out = out.merge(
        product_daily[[product_key, "date"] + product_columns],
        left_on=[product_key, "_date"],
        right_on=[product_key, "date"],
        how="left"
    ).drop(columns="date")

    # ---- customer history ------------------------------------------------
    customer_daily = (
        out.groupby([customer_key, "_date"])
        .agg(
            orders=("order_id", "nunique"),
            lines=("sales", "size"),
            sales=("sales", "sum"),
            profit=("profit", "sum"),
            discount_sum=("discount", "sum")
        )
        .reset_index()
        .rename(columns={"_date": "date"})
    )

    customer_daily = _strictly_prior(
        customer_daily, customer_key,
        ["orders", "lines", "sales", "profit", "discount_sum"]
    )

    customer_daily["prior_customer_orders"] = customer_daily["prior_orders"]
    customer_daily["prior_customer_sales"] = customer_daily["prior_sales"]

    has_lines = customer_daily["prior_lines"] > 0
    has_sales = customer_daily["prior_sales"] > 0

    customer_daily["prior_customer_avg_discount"] = np.where(
        has_lines, customer_daily["prior_discount_sum"] / customer_daily["prior_lines"], np.nan
    )
    customer_daily["prior_customer_margin"] = np.where(
        has_sales, customer_daily["prior_profit"] / customer_daily["prior_sales"], np.nan
    )

    previous_date = customer_daily.groupby(customer_key)["date"].shift(1)
    customer_daily["days_since_last_order"] = (
        customer_daily["date"] - previous_date
    ).dt.days

    customer_columns = [
        "prior_customer_orders", "prior_customer_sales",
        "prior_customer_avg_discount", "prior_customer_margin",
        "days_since_last_order"
    ]

    out = out.merge(
        customer_daily[[customer_key, "date"] + customer_columns],
        left_on=[customer_key, "_date"],
        right_on=[customer_key, "date"],
        how="left"
    ).drop(columns=["date", "_date", "_loss"])

    # Merges return a fresh index; restore the caller's (row order is kept)
    out.index = df.index

    return out
