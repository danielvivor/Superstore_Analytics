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
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from analysis import dataset_overview, mix_rate_decomposition  # noqa: E402
from dashboard_logic import (  # noqa: E402
    apply_filters,
    behavioural_clusters,
    cluster_actions,
    controlled_discount_effect,
    csv_bytes,
    describe_controlled_effect,
    describe_discounts,
    describe_groups,
    describe_segment_discounts,
    describe_shipping,
    describe_statistics,
    describe_structure,
    describe_trends,
    discount_overview,
    format_cluster_profile,
    format_controlled_effect,
    format_discount_bands,
    format_discount_levels,
    format_group_table,
    format_product_table,
    format_growth_table,
    format_segment_table,
    format_shipping_table,
    format_statistics_summary,
    format_yearly_table,
    group_overview,
    kpi_changes,
    kpi_summary,
    margin_matrix,
    product_lists,
    segment_discount_response,
    segment_overview,
    shipping_overview,
    statistics_overview,
    trend_overview
)
from data_processing import clean_data  # noqa: E402
from database import describe_source, get_database_url, load_raw_safely  # noqa: E402
from model_reports import describe_model_report, load_model_report  # noqa: E402
from visualisations import (  # noqa: E402
    plot_cluster_profile,
    plot_count_heatmap,
    plot_cluster_scatter,
    plot_discount_band_profitability,
    plot_low_vs_high_discount_margin,
    plot_margin_heatmap,
    plot_margin_with_ci,
    plot_mean_with_ci,
    plot_model_comparison,
    plot_monthly_series,
    plot_profit_by_discount_level,
    plot_profit_change_effects,
    plot_precision_recall_curves,
    plot_sales_vs_profit_share,
    plot_seasonal_index,
    plot_trend_decomposition
)

DATA_PATH = ROOT / "data" / "superstore.csv"
REPORT_PATH = ROOT / "outputs" / "model_report.json"

st.set_page_config(
    page_title="Superstore Analytics",
    page_icon="📊",
    layout="wide"
)


# ----------------------------------------------------------------------
# Data and filters
# ----------------------------------------------------------------------

@st.cache_data(show_spinner="Loading data...")
def get_data(path, url=None):
    """
    Load and clean the dataset once per session.

    Reads from the database when a URL is given, otherwise from the CSV.
    Returns the cleaned data, where it came from, and a notice if the
    database was wanted but could not be used.
    """
    raw, source, notice = load_raw_safely(path, url)

    return clean_data(raw, verbose=False), source, notice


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


@st.cache_data(show_spinner="Comparing segments...")
def cached_segment_overview(df):
    """Segment results judged per customer."""
    return segment_overview(df)


@st.cache_data(show_spinner=False)
def cached_segment_discounts(df):
    """How segments use and respond to discounts."""
    return segment_discount_response(df)


@st.cache_data(show_spinner="Finding behavioural clusters...")
def cached_clusters(df, reference_date):
    """K-Means clusters on recency, frequency and monetary value."""
    return behavioural_clusters(df, reference_date)


@st.cache_data(show_spinner="Analysing shipping...")
def cached_shipping_overview(df):
    """Ship mode results at order level, with intervals."""
    return shipping_overview(df)


@st.cache_data(show_spinner="Running the statistical tests...")
def cached_statistics_overview(df):
    """The hypothesis tests of Notebook 07 on the selection."""
    return statistics_overview(df)


@st.cache_data(show_spinner="Analysing trends and seasonality...")
def cached_trend_overview(df, first_order, last_order):
    """Monthly trends, seasonality, growth and drivers for the selection."""
    return trend_overview(df, first_order, last_order)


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


def page_customers(df, all_data):
    st.header("Customers")
    st.caption("Every figure follows the filters in the sidebar.")

    # ---- segments -----------------------------------------------------
    st.subheader("Customer segments")
    st.caption(
        "Judged per customer, not per order line: a customer's lines are not independent, so the "
        "intervals come from resampling customers."
    )

    table, company_margin = cached_segment_overview(df)

    for sentence in describe_groups(table, company_margin, noun="segment", unit="customers"):
        st.write(sentence)

    st.dataframe(format_segment_table(table))

    left, right = st.columns(2)

    with left:
        show_figure(
            plot_margin_with_ci(
                table, company_margin=company_margin,
                title="Profit margin by segment (95% interval)"
            )
        )

    with right:
        show_figure(
            plot_mean_with_ci(
                table, "mean_profit_per_customer", "mean_ci_low", "mean_ci_high",
                median="median_profit_per_customer",
                title="Profit per customer (95% interval)", ylabel="Profit per customer"
            )
        )

    st.subheader("Do segments respond to discounts differently?")

    response = cached_segment_discounts(df)

    for sentence in describe_segment_discounts(response):
        st.write(sentence)

    st.dataframe(
        response["table"].rename(
            columns={
                "order_lines": "Order lines",
                "average_discount_pct": "Average discount (%)",
                "high_discount_share_pct": "Lines discounted 30%+ (%)",
                "profit_rho": "Spearman: discount vs profit",
                "profit_ci_low": "95% low",
                "profit_ci_high": "95% high",
                "quantity_rho": "Spearman: discount vs quantity"
            }
        ).round(2)
    )

    if len(response["differences"]):
        st.caption("Pairwise comparison of the discount-profit relationship (Holm-adjusted p-values)")
        st.dataframe(response["differences"].round(4))

    # ---- behavioural clusters -----------------------------------------
    st.subheader("Behavioural clusters")
    st.caption(
        "Customers grouped by how recently, how often and how much they buy (K-Means on recency, "
        "frequency, sales and profit). These are behavioural clusters, not the Segment field above. "
        "Recency is measured to the end of the full dataset, so it keeps its meaning when filters change."
    )

    reference_date = all_data["order_date"].max() + pd.Timedelta(days=1)

    result = cached_clusters(df, reference_date)

    if result is None:
        st.info(
            "Fewer than 60 customers match the current filters, which is too few to look for "
            "behavioural groups. Widen the selection."
        )
        return

    metrics = st.columns(4)
    metrics[0].metric("Clusters", f"{result['k']}")
    metrics[1].metric("Silhouette", f"{result['silhouette']:.2f}")
    metrics[2].metric("Stability (agreement)", f"{result['stability_mean']:.2f}")
    metrics[3].metric(
        "Overlap with Segment (Cramer's V)",
        "n/a" if np.isnan(result["cramers_v"]) else f"{result['cramers_v']:.2f}"
    )

    st.write(describe_structure(result))

    left, right = st.columns(2)

    with left:
        show_figure(plot_cluster_scatter(result["pca"], explained_variance=result["explained_variance"]))

    with right:
        show_figure(plot_cluster_profile(result["z_means"]))

    st.markdown("**Cluster profile**")
    st.dataframe(format_cluster_profile(result["profile"]))

    st.markdown("**Segment mix of each cluster (% of the cluster's customers)**")
    st.dataframe(result["segment_mix"].round(1))

    st.markdown("**Suggested actions**")

    for action in cluster_actions(result["profile"]):
        st.write(f"- {action}")

    with st.expander("How to read this page"):
        st.markdown(
            """
- **Segment status** compares a segment's margin with the overall margin of the selection. A segment with fewer than 30 customers is marked *Too few customers to judge*.
- **Mean vs median profit per customer**: a few very profitable or loss-making customers can pull the mean, so the median is shown too.
- **Silhouette** runs from -1 to 1; below about 0.25 the clusters are a convenient partition rather than natural groups. **Stability** is the average agreement (adjusted Rand index) between runs from different random starts; above about 0.8 is stable.
- **Cramer's V** measures how closely the clusters match the Segment field (0 = unrelated, 1 = identical).
- Cluster names come from fixed rules on how each cluster compares with the average customer. The cut-offs are working assumptions.
- Details and tests: Notebooks 05 and 08.
            """
        )


def page_shipping(df, all_data):
    st.header("Shipping")
    st.caption(
        "Every figure follows the filters in the sidebar. Ship mode and shipping time belong to the "
        "order, so shipping is analysed per order, not per order line."
    )

    overview = cached_shipping_overview(df)

    for sentence in describe_shipping(overview):
        st.write(sentence)

    by_mode = overview["by_mode"]
    company_margin = overview["company_margin"]

    st.subheader("Ship mode performance")
    st.dataframe(format_shipping_table(by_mode))

    left, right = st.columns(2)

    with left:
        show_figure(
            plot_margin_with_ci(
                by_mode, company_margin=company_margin,
                title="Profit margin by ship mode (95% interval)"
            )
        )

    with right:
        show_figure(
            plot_count_heatmap(
                overview["days_by_mode"], title="Orders by ship mode and days to ship"
            )
        )

    st.subheader("Expedited against Standard Class")
    st.caption(
        "Expedited here means every mode other than Standard Class (a working definition). "
        "Margins carry a 95% interval from resampling orders."
    )

    service = overview["service"]

    st.dataframe(format_shipping_table(service, index_label="Service"))

    if len(service) > 1:
        show_figure(
            plot_margin_with_ci(
                service, company_margin=company_margin,
                title="Profit margin: expedited vs Standard Class (95% interval)"
            )
        )

    st.subheader("Does shipping speed relate to profit?")
    st.caption(
        "Days to ship is largely set by the ship mode, so the first row mixes the two. The rows "
        "'Within ...' compare orders sent the same way, which separates speed from mode."
    )

    speed = overview["speed_profit"].copy()
    speed["p_value"] = speed["p_value"].map("{:.2g}".format)

    st.dataframe(
        speed.rename(
            columns={
                "coefficient": "Spearman",
                "ci_low": "95% low",
                "ci_high": "95% high",
                "p_value": "p-value",
                "n": "Orders",
                "effect_size": "Effect size"
            }
        ).round(3)
    )

    st.subheader("Do regions ship at different speeds?")

    regional = overview["regional_days"]

    left, right = st.columns(2)

    with left:
        show_figure(
            plot_mean_with_ci(
                regional, "mean", "ci_low", "ci_high", median="median",
                title="Average days to ship by region (95% interval)", ylabel="Days to ship"
            )
        )

    with right:
        st.dataframe(
            regional.rename(
                columns={"n": "Orders", "mean": "Mean days", "median": "Median days",
                         "ci_low": "95% low", "ci_high": "95% high"}
            ).round(2)
        )

        if overview["regional_effect"] is not None:
            effect = overview["regional_effect"]
            st.write(
                f"Kruskal-Wallis effect size for days to ship by region: {effect['effect_size']} "
                f"(epsilon-squared {effect['epsilon_squared']:.3f}). "
                "A small gap in days may be statistically detectable but not operationally relevant."
            )

    with st.expander("Limitations and how to read this page"):
        st.markdown(
            """
- **There is no shipping cost in the data.** The financial effect of a ship mode can only be judged through the profit and margin recorded, not through what shipping cost or what the customer was charged for it.
- **Days to ship is order-to-ship time**, not delivery time, so it does not measure what the customer experienced.
- **Customers choose their ship mode**, so differences between modes may reflect who chooses them and what they buy. The margin comparison does not adjust for that.
- A mode with fewer than 30 orders in the selection is marked *Too few orders to judge*.
- Details and tests: Notebooks 06 and 07.
            """
        )


def page_trends(df, all_data):
    st.header("Trends and Seasonality")
    st.caption(
        "Every figure follows the filters in the sidebar. Trends are by order date. Months that the "
        "dataset covers only partly are left out, and the span follows the years selected."
    )

    overview = cached_trend_overview(df, all_data["order_date"].min(), all_data["order_date"].max())

    for sentence in describe_trends(overview):
        st.write(sentence)

    monthly = overview["monthly"]

    if len(monthly) == 0:
        return

    st.subheader("Monthly series")
    show_figure(plot_monthly_series(monthly))

    yearly = overview["yearly"]

    if len(yearly):
        st.subheader("Calendar years")
        st.dataframe(format_yearly_table(yearly))

        valid = overview["yoy"].dropna(subset=["sales_yoy_pct"])

        if len(valid):
            st.caption(
                f"Against the same month a year earlier, sales grew in {int((valid['sales_yoy_pct'] > 0).sum())} "
                f"and fell in {int((valid['sales_yoy_pct'] < 0).sum())} of {len(valid)} months."
            )

    seasonality = overview["seasonality"]

    if seasonality is not None:
        st.subheader("Seasonality")
        st.caption(
            "Each month as a percentage of its own year's average month, averaged over years. A "
            "permutation test asks whether the pattern is stronger than chance, and consistency asks "
            "whether each year follows the shape of the other years. With only a few years, treat the "
            "index for any single month as rough."
        )

        left, right = st.columns(2)

        with left:
            show_figure(plot_seasonal_index(seasonality["index_orders"], title="Seasonal index: orders"))

        with right:
            show_figure(plot_seasonal_index(seasonality["index_sales"], title="Seasonal index: sales"))

        tests = seasonality["tests"][["spread", "p_value", "eta_squared", "n_years"]].copy()
        tests["consistency"] = [seasonality["consistency"][name].mean() for name in tests.index]
        tests["n_years"] = tests["n_years"].astype(int)

        st.dataframe(
            tests.rename(
                columns={
                    "spread": "Spread (index points)",
                    "p_value": "Permutation p-value",
                    "eta_squared": "Share explained by month",
                    "n_years": "Years",
                    "consistency": "Year-to-year consistency"
                }
            ).round(3)
        )

    growth = overview["growth"]

    if growth is not None:
        st.subheader("Underlying trend, seasonality held fixed")
        st.caption(
            "Growth per year from one regression of each series on a time trend plus a separate effect for "
            "each calendar month. The 95% interval comes from a block bootstrap, which allows for "
            "month-to-month dependence. A trend is called rising or falling only if the whole interval is "
            "on one side of zero."
        )

        st.dataframe(format_growth_table(growth))

        choice = st.selectbox("Show the decomposition for", ["Sales", "Orders", "Profit"])
        frame = overview["decomposition"][choice.lower()]

        show_figure(
            plot_trend_decomposition(frame, title=f"{choice}: observed, seasonally adjusted and trend", ylabel=choice)
        )

    drivers = overview["drivers"]

    if drivers is not None:
        st.subheader(f"What drove the change in profit, {drivers['year_a']} to {drivers['year_b']}?")
        st.caption(
            "Profit is sales times margin, so a group's change splits exactly into a sales effect (more or "
            "fewer sales at the old margin) and a margin effect (a different margin on the new sales). The "
            "total change is the same whichever way the business is divided, but the split between the two "
            "effects depends on how the groups are drawn. This describes where profit moved, not why."
        )

        tables = drivers["tables"]

        left, right = st.columns(2)

        with left:
            show_figure(plot_profit_change_effects(tables["Category"], title="By category"))

        with right:
            show_figure(plot_profit_change_effects(tables["Region"], title="By region"))

        for label, table in tables.items():
            st.markdown(f"**{label}**")
            st.dataframe(
                table[["profit_a", "profit_b", "change", "sales_effect", "margin_effect"]]
                .rename(
                    columns={
                        "profit_a": f"Profit {drivers['year_a']}",
                        "profit_b": f"Profit {drivers['year_b']}",
                        "change": "Change",
                        "sales_effect": "Sales effect",
                        "margin_effect": "Margin effect"
                    }
                ).round(0)
            )

    with st.expander("Limitations and how to read this page"):
        st.markdown(
            """
- **A few years is not much.** Four years gives four observations of each calendar month, so seasonal indices are rough and growth intervals wide. A real pattern can go undetected and a chance pattern can look real, which is why a pattern must be both significant and repeated across years to be called dependable.
- Growth assumes a constant percentage per year. A one-off step change would be averaged into the trend.
- The trend estimate is not available if any month in the selection has no orders or the selection spans fewer than 24 months. The page says so instead of showing a misleading figure.
- Nothing here can say whether a movement came from the economy, competitors, promotions or prices.
- Details and tests: Notebook 12.
            """
        )


def page_statistics(df, all_data):
    st.header("Statistical Tests")
    st.caption(
        "The hypothesis tests of Notebook 07, run on the current selection. A small p-value says a pattern "
        "is unlikely to be chance; the effect size says whether it is big enough to matter. Read both."
    )

    overview = cached_statistics_overview(df)

    for sentence in describe_statistics(overview):
        st.write(sentence)

    summary = overview["summary"]

    if len(summary) == 0:
        return

    st.subheader("Summary of tests")
    st.dataframe(format_statistics_summary(summary))

    if overview["dunn"]:
        st.subheader("Which groups differ?")
        st.caption("Pairwise comparisons after Kruskal-Wallis (Dunn's test, Holm-adjusted). A positive z means the first group has higher profit.")

        for label, table in overview["dunn"].items():
            with st.expander(f"{label}: pairwise comparisons"):
                st.dataframe(table.round(4))

    robustness = overview["robustness"]

    if len(robustness):
        st.subheader("The same tests on orders and customers")
        st.caption(
            "Region and ship mode belong to the order, and segment to the customer. Repeating the tests there "
            "removes the repeated-lines problem. If the conclusion changes, the line-level result leaned on it."
        )

        shown = robustness.rename(
            columns={
                "statistic": "H statistic",
                "p_value": "p-value",
                "epsilon_squared": "Epsilon-squared",
                "effect_size": "Effect size",
                "same_conclusion_as_line_level": "Same conclusion as line level"
            }
        ).copy()
        shown["p-value"] = shown["p-value"].map("{:.2g}".format)

        st.dataframe(shown.round(4))

    controlled = overview["controlled"]

    if controlled is not None:
        st.subheader("Discount after comparing like with like")
        st.caption(
            "Margin per line modelled on discount, alone and then with controls for sub-category, region, "
            "segment and ship mode, with standard errors clustered by customer."
        )

        st.dataframe(format_controlled_effect(controlled))

        partial = overview["partial"]

        if partial is not None:
            st.write(
                f"Rank-based check (partial Spearman, same controls): {partial['coefficient']:.3f} "
                f"(95% interval {partial['ci_low']:.3f} to {partial['ci_high']:.3f}; {partial['effect_size']} effect)."
            )

    with st.expander("Conventions and limits"):
        st.markdown(
            """
- **Significance level 5%**, with p-values adjusted by **Holm's method** across the tests listed, because several tests are run at once. The adjustment covers the summary table only, not the extra pairwise and robustness tables.
- **Effect sizes**: correlations below 0.1 are negligible, below 0.3 small, below 0.5 medium, otherwise large; for Kruskal-Wallis, epsilon-squared below 0.01 is negligible, below 0.06 small, below 0.14 medium, otherwise large. These are common conventions, not laws.
- **Not rejecting the null hypothesis is not proof of no effect**: it means this data cannot detect one.
- **Independence**: lines of the same order or customer are not independent, so line-level p-values are somewhat too small. The order- and customer-level repeats and the clustered model reduce this problem but do not remove it.
- **Association, not cause**: controlling for sub-category, region, segment and ship mode compares like with like on those variables only; unobserved factors such as product cost can still drive both discounts and margin.
- A narrow selection leaves fewer tests that can be run; skipped tests are listed above with the reason.
            """
        )


def page_models(df, all_data):
    st.header("Models")
    st.caption(
        "Unlike the other pages, this page does not follow the sidebar filters. The models are trained once "
        "on the full dataset (earlier years train, the final year tests) and the results are saved to a file. "
        "Rerun `python scripts/train_models.py` after the data or models change."
    )

    report = load_model_report(REPORT_PATH)

    if report is None:
        st.info(
            "No saved model results were found at outputs/model_report.json. "
            "Run `python scripts/train_models.py` from the repository root, then reload this page."
        )
        return

    meta = report["meta"]

    st.caption(
        f"Results saved {meta['trained_at'][:16].replace('T', ' ')} UTC. Test period "
        f"{meta['test_start'][:10]} to {meta['test_end'][:10]}; scikit-learn {meta['scikit_learn']}; seed {meta['seed']}."
    )

    for sentence in describe_model_report(report):
        st.write(sentence)

    # ---- profit margin -------------------------------------------------
    regression = report["regression"]

    st.subheader("Profit margin model")
    st.caption(
        f"Predicts {regression['target']} from information known when the order is placed. Lower error is better. "
        "Feature sets: A is the requirements' list (sales, quantity, discount, category, sub-category, region, "
        "segment, ship mode); B adds history of the product and customer without any profit information; "
        "C adds profit-based history."
    )

    results = pd.DataFrame(regression["results"])

    left, right = st.columns(2)

    with left:
        show_figure(plot_model_comparison(results, metric="rmse", title="Test-period RMSE (lower is better)"))

    with right:
        st.dataframe(
            results.rename(
                columns={"model": "Model", "feature_set": "Feature set", "rmse": "RMSE", "mae": "MAE", "r2": "R-squared"}
            ).set_index("Model").round(4)
        )

    st.markdown("**Is one model really better than another?**")
    st.caption(
        "Difference in RMSE with a 95% interval from resampling test orders. A negative difference means the first "
        "model has the lower error; if the interval excludes zero the gap is unlikely to be chance."
    )

    comparisons = pd.DataFrame(regression["comparisons"]).set_index("comparison")

    st.dataframe(
        comparisons[["rmse_a", "rmse_b", "difference", "relative_change_pct", "ci_low", "ci_high"]]
        .rename(
            columns={
                "rmse_a": "RMSE first", "rmse_b": "RMSE second", "difference": "Difference",
                "relative_change_pct": "Change (%)", "ci_low": "95% low", "ci_high": "95% high"
            }
        ).round(4)
    )

    # ---- loss classifier ------------------------------------------------
    st.subheader("Loss classifier")

    classification = report["classification"]

    if classification is None:
        st.info("The loss classifier was not trained: the training period has too few calendar years to validate it.")
    else:
        targets = classification["targets"]
        interval = classification["interval"]

        st.caption(
            "Flags order lines that will lose money (positive class), with lines of exactly zero profit left out. "
            f"The decision threshold ({classification['threshold']:.2f}) and the better of the two models were chosen "
            "on validation years inside the training period, never on the test period."
        )

        metrics = st.columns(4)
        metrics[0].metric("Recall", f"{interval['recall']:.2f}", f"target {targets['recall']:.2f}", delta_color="off")
        metrics[1].metric("Precision", f"{interval['precision']:.2f}", f"target {targets['precision']:.2f}", delta_color="off")
        metrics[2].metric("Best model", classification["best_model"])
        metrics[3].metric("Losses in test period", f"{classification['prevalence_test'] * 100:.1f}%")

        rows = pd.DataFrame(classification["results"])

        rule = rows[rows["model"].str.startswith("Rule")].iloc[0]

        curves = {f"{classification['best_model']}": classification["curves"]["best"]}

        if classification["best_model"] != "Logistic regression":
            curves["Logistic regression"] = classification["curves"]["logistic"]

        left, right = st.columns(2)

        with left:
            show_figure(
                plot_precision_recall_curves(
                    curves,
                    operating_point=(interval["recall"], interval["precision"]),
                    targets=targets,
                    prevalence=classification["prevalence_test"],
                    rule_point=(rule["recall"], rule["precision"])
                )
            )

        with right:
            st.dataframe(
                rows.rename(
                    columns={
                        "model": "Model", "validation_pr_auc": "Validation PR-AUC", "threshold": "Threshold",
                        "precision": "Precision", "recall": "Recall", "f1": "F1", "pr_auc": "PR-AUC",
                        "roc_auc": "ROC-AUC", "flagged_pct": "Lines flagged (%)"
                    }
                ).set_index("Model").round(3)
            )

            st.write(
                f"95% interval, test period: recall {interval['recall_ci_low']:.2f} to {interval['recall_ci_high']:.2f}; "
                f"precision {interval['precision_ci_low']:.2f} to {interval['precision_ci_high']:.2f} "
                "(from resampling test orders)."
            )

    with st.expander("Limits and how to read this page"):
        st.markdown(
            """
- **Snapshot settings.** The models use fixed, modest settings, not the tuned results of Notebook 11. They are meant to show the shape of the result, with intervals, not the best achievable score.
- **One test year.** Every test-period figure carries sampling noise, which is why intervals are shown, and none of it says how the models would do in a different year.
- **Margin, not currency.** The profit model predicts margin per line. Currency profit has a very heavy tail and is much harder to predict; see Notebooks 09 and 11.
- **Association, not cause.** The models find patterns that predict margin or loss. They do not say what would happen if a discount were changed.
- **No cost data.** Lines can lose money for reasons the data does not record, which no model on these features can predict.
- **Targets are working numbers**: recall and precision of 0.60. What is good enough depends on what a missed loss and a false alarm each cost.
- Details and tests: Notebooks 09, 10 and 11.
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

    st.caption("Data source: " + describe_source(DATA_SOURCE["source"], DATA_SOURCE["url"], DATA_PATH.name))

    st.markdown(
        """
**Limits to keep in mind.** The data has no cost or shipping-cost information, covers a single historical
period, and shows association rather than cause. Each analysis notebook states its own limitations.
        """
    )


# Where the data came from this run; filled in by main() and shown on the About page.
DATA_SOURCE = {"source": "csv", "url": None}

PAGES = {
    "Executive Summary": page_executive_summary,
    "Regions": page_regions,
    "Products": page_products,
    "Discounts": page_discounts,
    "Customers": page_customers,
    "Shipping": page_shipping,
    "Trends": page_trends,
    "Statistics": page_statistics,
    "Models": page_models,
    "About the data": page_about
}


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def main():
    database_url = get_database_url()

    if database_url is None and not DATA_PATH.exists():
        st.error(
            f"Data file not found at {DATA_PATH}. "
            "Place the Superstore CSV at data/superstore.csv and rerun."
        )
        st.stop()

    try:
        data, source, notice = get_data(str(DATA_PATH), database_url)
    except FileNotFoundError:
        st.error(
            "The database could not be used and the CSV file is missing. "
            f"Check DATABASE_URL, or place the Superstore CSV at {DATA_PATH}."
        )
        st.stop()
    DATA_SOURCE.update(source=source, url=database_url)

    if notice:
        st.warning(notice)

    st.title("📊 Superstore Analytics Dashboard")

    page = st.sidebar.radio("Page", list(PAGES))

    filtered = sidebar_filters(data)

    if filtered.empty:
        st.warning("No order lines match the selected filters. Widen the selection.")
        st.stop()

    PAGES[page](filtered, data)


main()
