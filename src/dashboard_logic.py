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
