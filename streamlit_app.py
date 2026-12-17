"""
streamlit_app.py

Superstore Analytics Dashboard.

Run from the repository root:

    streamlit run streamlit_app.py

The calculations live in src/ (dashboard_logic.py, analysis.py); this file
only arranges them on the page.
"""

import sys
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from analysis import dataset_overview  # noqa: E402
from dashboard_logic import apply_filters, kpi_changes, kpi_summary  # noqa: E402
from data_processing import clean_data, load_data  # noqa: E402

DATA_PATH = ROOT / "data" / "superstore.csv"

st.set_page_config(
    page_title="Superstore Analytics",
    page_icon="📊",
    layout="wide"
)


# ----------------------------------------------------------------------
# Data and filters
# ----------------------------------------------------------------------

@st.cache_data(show_spinner="Loading data...")
def get_data(path):
    """Load and clean the dataset once per session."""
    return clean_data(load_data(path), verbose=False)


def sidebar_filters(df):
    """Draw the sidebar filters and return the order lines that match."""
    st.sidebar.header("Filters")

    regions = sorted(df["region"].dropna().unique())
    categories = sorted(df["category"].dropna().unique())
    segments = sorted(df["segment"].dropna().unique())
    years = sorted(df["order_date"].dt.year.dropna().unique().tolist())

    selected_regions = st.sidebar.multiselect("Region", regions, default=regions)
    selected_categories = st.sidebar.multiselect("Category", categories, default=categories)
    selected_segments = st.sidebar.multiselect("Customer segment", segments, default=segments)
    selected_years = st.sidebar.multiselect("Order year", years, default=years)

    discount_range = st.sidebar.slider(
        "Discount range", min_value=0.0, max_value=1.0, value=(0.0, 1.0), step=0.05
    )

    filtered = apply_filters(
        df,
        regions=selected_regions,
        categories=selected_categories,
        segments=selected_segments,
        years=selected_years,
        discount_range=discount_range
    )

    st.sidebar.caption(f"{len(filtered):,} of {len(df):,} order lines selected")

    return filtered


# ----------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------

def money(value):
    return f"${value:,.0f}"


def percent(value):
    return "n/a" if np.isnan(value) else f"{value:.1f}%"


def delta_label(changes, key, unit):
    """Text for the small change shown under a KPI, or None if unavailable."""
    if changes is None or np.isnan(changes[key]):
        return None

    suffix = "%" if unit == "%" else " pp"

    return f"{changes[key]:+.1f}{suffix} vs {changes['previous_year']}"


# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------

def page_executive_summary(df, all_data):
    st.header("Executive Summary")
    st.caption("Every figure follows the filters in the sidebar.")

    kpis = kpi_summary(df)
    changes = kpi_changes(df)

    top = st.columns(3)
    bottom = st.columns(3)

    top[0].metric("Total sales", money(kpis["sales"]), delta_label(changes, "sales_pct", "%"))
    top[1].metric("Total profit", money(kpis["profit"]), delta_label(changes, "profit_pct", "%"))
    top[2].metric("Profit margin", percent(kpis["profit_margin_pct"]), delta_label(changes, "margin_pp", "pp"))

    bottom[0].metric("Orders", f"{kpis['orders']:,}", delta_label(changes, "orders_pct", "%"))
    bottom[1].metric(
        "Loss-making lines",
        percent(kpis["loss_making_share_pct"]),
        delta_label(changes, "loss_share_pp", "pp"),
        delta_color="inverse"
    )
    bottom[2].metric(
        "Average discount",
        percent(kpis["average_discount_pct"]),
        delta_label(changes, "discount_pp", "pp"),
        delta_color="inverse"
    )

    if changes is None:
        st.caption(
            "No year-on-year change is shown: the selection needs two consecutive calendar years."
        )
    else:
        st.caption(
            f"Changes compare {changes['latest_year']} with {changes['previous_year']} "
            "within the current selection."
        )

    with st.expander("How these figures are calculated"):
        st.markdown(
            """
- **Order line**: one row of the data. **Order**: a distinct order ID, which can have several lines.
- **Profit margin**: total profit divided by total sales for the selection. It is never an average of line-level margins.
- **Loss-making line**: an order line with profit below zero.
- **Average discount**: the mean discount over order lines.
- **Change**: the latest year in the selection against the year before it. Sales, profit and orders show a percentage change; margin, loss share and discount show a change in percentage points.
            """
        )


def page_about(df, all_data):
    st.header("About the data")

    st.markdown(
        """
This dashboard summarises an analytics project on the Superstore sales dataset: exploratory analysis,
business analysis by discount, region, product, customer and shipping, statistical testing, and machine learning.
The figures here are the full dataset; the sidebar filters do not apply to this table.
        """
    )

    st.dataframe(dataset_overview(all_data), hide_index=True)

    st.markdown(
        """
**Limits to keep in mind.** The data has no cost or shipping-cost information, covers a single historical
period, and shows association rather than cause. Each analysis notebook states its own limitations.
        """
    )


PAGES = {
    "Executive Summary": page_executive_summary,
    "About the data": page_about
}


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def main():
    if not DATA_PATH.exists():
        st.error(
            f"Data file not found at {DATA_PATH}. "
            "Place the Superstore CSV at data/superstore.csv and rerun."
        )
        st.stop()

    data = get_data(str(DATA_PATH))

    st.title("📊 Superstore Analytics Dashboard")

    page = st.sidebar.radio("Page", list(PAGES))

    filtered = sidebar_filters(data)

    if filtered.empty:
        st.warning("No order lines match the selected filters. Widen the selection.")
        st.stop()

    PAGES[page](filtered, data)


main()
