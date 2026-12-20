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

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from analysis import dataset_overview, mix_rate_decomposition  # noqa: E402
from dashboard_logic import (  # noqa: E402
    apply_filters,
    controlled_discount_effect,
    csv_bytes,
    describe_controlled_effect,
    describe_discounts,
    describe_groups,
    discount_overview,
    format_controlled_effect,
    format_discount_bands,
    format_discount_levels,
    format_group_table,
    format_product_table,
    group_overview,
    kpi_changes,
    kpi_summary,
    margin_matrix,
    product_lists
)
from data_processing import clean_data, load_data  # noqa: E402
from visualisations import (  # noqa: E402
    plot_discount_band_profitability,
    plot_low_vs_high_discount_margin,
    plot_margin_heatmap,
    plot_margin_with_ci,
    plot_profit_by_discount_level,
    plot_sales_vs_profit_share
)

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


@st.cache_data(show_spinner=False)
def cached_group_overview(df, group):
    """Group table with confidence intervals; cached because the bootstrap takes a moment."""
    return group_overview(df, group)


@st.cache_data(show_spinner="Analysing discounts...")
def cached_discount_overview(df):
    """Discount results for the selection."""
    return discount_overview(df)


@st.cache_data(show_spinner="Fitting the controlled model...")
def cached_controlled_effect(df):
    """Discount effect with and without controls for product mix."""
    return controlled_discount_effect(df)


@st.cache_data(show_spinner="Building product lists...")
def cached_product_lists(df):
    """Product summary, loss-making list and recommendations for the selection."""
    return product_lists(df)


# ----------------------------------------------------------------------
# Formatting helpers
# ----------------------------------------------------------------------

def show_figure(figure):
    """Draw a Matplotlib figure on the page, then free it."""
    st.pyplot(figure)
    plt.close(figure)


def money(value):
    return f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"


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


def page_regions(df, all_data):
    st.header("Regional Performance")
    st.caption("Every figure follows the filters in the sidebar.")

    table, company_margin = cached_group_overview(df, "region")

    for sentence in describe_groups(table, company_margin, noun="region"):
        st.write(sentence)

    st.subheader("Sales, profit and margin by region")
    st.dataframe(format_group_table(table, "Region"))

    left, right = st.columns(2)

    with left:
        show_figure(
            plot_margin_with_ci(
                table, company_margin=company_margin,
                title="Profit margin by region (95% interval)"
            )
        )

    with right:
        show_figure(
            plot_sales_vs_profit_share(
                table, title="Share of sales vs share of profit"
            )
        )

    st.subheader("Is a regional gap really a product-mix story?")
    st.caption(
        "Regions sell different mixes of products, and categories earn different margins. "
        "The table splits each region's margin gap to the overall margin into a mix effect "
        "(selling a different category mix) and a rate effect (earning more or less within "
        "the same categories). The two add up to the gap."
    )

    show_figure(
        plot_margin_heatmap(
            margin_matrix(df, "region", "category"),
            title="Profit margin (%) by region and category"
        )
    )

    decomposition = mix_rate_decomposition(df, group="region", mix="category")

    st.dataframe(
        decomposition.rename(
            columns={
                "margin_pct": "Margin (%)",
                "margin_at_company_mix_pct": "Margin at overall category mix (%)",
                "mix_effect_pp": "Mix effect (pp)",
                "rate_effect_pp": "Rate effect (pp)",
                "gap_pp": "Gap to overall (pp)"
            }
        ).round(2)
    )

    with st.expander("How to read this page"):
        st.markdown(
            """
- **Status** compares a region's margin with the overall margin of the current selection. *Underperforming* or *Outperforming* means the whole 95% interval lies below or above it. The interval comes from resampling order lines, which treats lines as independent, so it is somewhat optimistic.
- A region with fewer than 30 order lines in the selection is marked *Too few lines to judge*: an interval from so little data would be misleading.
- **Share of sales vs share of profit**: a region whose profit bar is much shorter than its sales bar sells a lot but earns little.
- The statistical tests behind these comparisons are in Notebooks 03 and 07.
            """
        )


def page_products(df, all_data):
    st.header("Product Performance")
    st.caption("Every figure follows the filters in the sidebar.")

    # ---- categories --------------------------------------------------
    category_table, company_margin = cached_group_overview(df, "category")

    st.subheader("Categories")

    for sentence in describe_groups(category_table, company_margin, noun="category"):
        st.write(sentence)

    st.dataframe(format_group_table(category_table, "Category"))

    left, right = st.columns(2)

    with left:
        show_figure(
            plot_margin_with_ci(
                category_table, company_margin=company_margin,
                title="Profit margin by category (95% interval)"
            )
        )

    with right:
        show_figure(
            plot_sales_vs_profit_share(
                category_table, title="Share of sales vs share of profit"
            )
        )

    # ---- sub-categories ----------------------------------------------
    st.subheader("Sub-categories")

    sub_table, _ = cached_group_overview(df, "sub_category")
    sub_table = sub_table.copy()
    sub_table.insert(
        0, "category",
        df.drop_duplicates("sub_category").set_index("sub_category")["category"]
    )

    for sentence in describe_groups(sub_table, company_margin, noun="sub-category"):
        st.write(sentence)

    show_figure(
        plot_margin_with_ci(
            sub_table, company_margin=company_margin, horizontal=True,
            title="Profit margin by sub-category (95% interval)"
        )
    )

    st.dataframe(format_group_table(sub_table, "Sub-category"))

    # ---- products ----------------------------------------------------
    lists = cached_product_lists(df)

    st.subheader("Consistently loss-making products")
    st.caption(
        "A product is consistently loss-making if its total profit is negative, at least half of "
        "its order lines lose money, and it has at least 5 order lines in the current selection. "
        "A narrower selection leaves fewer products with enough lines to be assessed."
    )

    if lists["assessed"] == 0:
        st.info("No product has at least 5 order lines in this selection, so products cannot be assessed.")
        return

    consistent = lists["consistent"]
    concentration = lists["concentration"]

    metrics = st.columns(3)
    metrics[0].metric("Products assessed", f"{lists['assessed']:,}")
    metrics[1].metric("Consistently loss-making", f"{len(consistent):,}")
    metrics[2].metric("Combined loss", money(consistent["total_profit"].sum()))

    if concentration["n_loss_products"] > 0:
        st.write(
            f"Net losses are spread across {concentration['n_loss_products']:,} products with negative "
            f"total profit. {concentration['products_for_50pct']:,} of them account for half of the "
            f"combined loss, and the worst 10 account for {concentration['top10_share_pct']:.0f}%."
        )

    if len(consistent) == 0:
        st.success("No product meets the definition of consistently loss-making in this selection.")
    else:
        shown = format_product_table(consistent)

        st.dataframe(shown.head(25))
        st.caption(f"Showing the {min(25, len(shown))} largest losses of {len(shown):,}.")

        st.download_button(
            "Download the full list (CSV)",
            data=csv_bytes(shown),
            file_name="consistently_loss_making_products.csv",
            mime="text/csv"
        )

    # ---- promote / review ---------------------------------------------
    st.subheader("Products to promote or review")

    cutoffs = lists["cutoffs"]
    classified = lists["classified"]

    st.caption(
        f"Among products with at least {cutoffs['min_lines']} order lines. "
        f"**Promote**: margin of {cutoffs['promote_margin_pct']:.1f}% or more (top quartile) and positive profit. "
        f"**Review, low margin**: margin of {cutoffs['review_margin_pct']:.1f}% or less (bottom quartile) "
        f"and sales above {money(cutoffs['median_sales_assessed'])}, the median. "
        "These quartile cut-offs are working assumptions, not business rules."
    )

    st.dataframe(classified["recommendation"].value_counts().rename("Products"))

    st.markdown("**Promote: highest profit first**")
    promote = classified[classified["recommendation"] == "Promote"].sort_values("total_profit", ascending=False)
    st.dataframe(format_product_table(promote).head(15))

    st.markdown("**Review, low margin and material sales: largest sales first**")
    review = classified[classified["recommendation"] == "Review: low margin, material sales"].sort_values(
        "total_sales", ascending=False
    )
    st.dataframe(format_product_table(review).head(15))

    st.download_button(
        "Download all product recommendations (CSV)",
        data=csv_bytes(format_product_table(classified)),
        file_name="product_recommendations.csv",
        mime="text/csv"
    )


def page_discounts(df, all_data):
    st.header("Discounts and Profitability")
    st.caption("Every figure follows the filters in the sidebar.")

    overview = cached_discount_overview(df)

    for sentence in describe_discounts(overview):
        st.write(sentence)

    threshold = overview["threshold"]["threshold_level"]
    rho = overview["spearman"]["coefficient"]
    high_from = overview["high_from"]

    metrics = st.columns(4)
    metrics[0].metric("Deterioration threshold", "None" if threshold is None else f"{threshold:.0%}")
    metrics[1].metric("Spearman: discount vs profit", "n/a" if np.isnan(rho) else f"{rho:.2f}")
    metrics[2].metric(f"Lines discounted {high_from:.0%}+", percent(overview["high_line_share_pct"]))
    metrics[3].metric("Share of losses in those lines", percent(overview["high_loss_share_pct"]))

    st.subheader("Profit by discount level")
    show_figure(plot_profit_by_discount_level(overview["by_level"]))
    st.dataframe(format_discount_levels(overview["by_level"]))

    st.subheader("Profit by discount band")
    st.caption(
        "Bands group the exact levels into tiers. The chart shows the average profit per line; "
        "the table also gives the median, which is less affected by a few extreme lines."
    )
    show_figure(plot_discount_band_profitability(overview["by_band"]))
    st.dataframe(format_discount_bands(overview["by_band"]))

    st.subheader("Where does heavy discounting hurt most?")
    st.caption(
        f"Margin on lines discounted below {high_from:.0%} against {high_from:.0%} or more, by sub-category. "
        "If high-discount lines are worse inside most sub-categories, the effect is not just product mix."
    )

    by_subcategory = overview["by_subcategory"]

    show_figure(plot_low_vs_high_discount_margin(by_subcategory, high_from=high_from))

    sub_display = by_subcategory.rename(
        columns={
            "order_lines": "Order lines",
            "average_discount": "Average discount",
            "high_discount_share_pct": "High-discount lines (%)",
            "profit_low_discount": "Profit, low discount",
            "profit_high_discount": "Profit, high discount",
            "margin_low_discount_pct": "Margin, low discount (%)",
            "margin_high_discount_pct": "Margin, high discount (%)",
            "spearman_discount_profit": "Spearman within sub-category"
        }
    ).round(2)

    sub_display.index.name = "Sub-category"
    st.dataframe(sub_display)

    st.subheader("Does the effect survive comparing like with like?")
    st.caption(
        "Margin per line is modelled on discount, first alone and then with controls for sub-category, "
        "region, segment and ship mode. Standard errors are clustered by customer."
    )

    effect = cached_controlled_effect(df)

    if effect is None:
        st.info(
            "This selection has too little variation in discount, or too few customers, "
            "to fit the controlled model."
        )
    else:
        st.write(describe_controlled_effect(effect))
        st.dataframe(format_controlled_effect(effect))

    with st.expander("How to read this page"):
        st.markdown(
            """
- **Deterioration threshold**: the lowest discount level at which total profit is negative and stays negative at every higher level. Discount takes only certain values, so the true tipping point lies between the last level before it and the threshold.
- **Spearman correlation** is used because discount takes few values and profit is heavily skewed. With thousands of lines the p-value is almost always tiny; look at the size of the coefficient and its interval.
- The comparison of sub-categories and the controlled model reduce, but do not remove, the risk that discounts go to products that were already low-margin. Unrecorded costs can still drive both.
- Details and tests: Notebooks 02 and 07.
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
    "Regions": page_regions,
    "Products": page_products,
    "Discounts": page_discounts,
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
