"""
streamlit_app.py

Superstore Analytics Dashboard

Portfolio project demonstrating:

- Business Analysis
- Statistics
- Machine Learning
- Data Visualisation
"""

import streamlit as st
import pandas as pd

from src.data_processing import (
    load_data,
    clean_data
)

from src.analysis import (
    analyze_discount_bands,
    customer_metrics
)

from src.visualisations import (
    plot_category_profit_margin,
    plot_discount_band_profitability,
    plot_regional_profit_margin
)


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Superstore Analytics",
    page_icon="📊",
    layout="wide"
)


# ==========================================================
# DATA LOADING
# ==========================================================

@st.cache_data
def get_data():
    df = load_data("data/superstore.csv")
    df = clean_data(df)
    return df


df = get_data()


# ==========================================================
# PAGE HEADER
# ==========================================================

st.title("📊 Superstore Analytics Dashboard")

st.markdown(
    """
    This dashboard summarises findings from a full analytics project
    exploring profitability, customer behaviour, regional performance,
    discounting practices, statistical testing, and machine learning.
    """
)

st.divider()


# ==========================================================
# KPI SECTION
# ==========================================================

st.header("Executive Summary")

total_sales = df["sales"].sum()

total_profit = df["profit"].sum()

total_orders = df["order_id"].nunique()

avg_discount = (
    df["discount"].mean() * 100
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Sales",
        f"${total_sales:,.0f}"
    )

with col2:
    st.metric(
        "Total Profit",
        f"${total_profit:,.0f}"
    )

with col3:
    st.metric(
        "Orders",
        f"{total_orders:,}"
    )

with col4:
    st.metric(
        "Average Discount",
        f"{avg_discount:.1f}%"
    )

st.divider()


# ==========================================================
# REGIONAL PERFORMANCE
# ==========================================================

st.header("Regional Performance")

regional_performance = (
    df.groupby("region")
    .agg(
        total_sales=("sales", "sum"),
        total_profit=("profit", "sum")
    )
)

regional_performance["profit_margin_pct"] = (
    regional_performance["total_profit"]
    /
    regional_performance["total_sales"]
) * 100

fig = plot_regional_profit_margin(
    regional_performance
)

st.pyplot(fig)

st.caption(
    "West is the strongest-performing region, while Central exhibits the weakest profitability."
)

st.divider()


# ==========================================================
# CATEGORY PERFORMANCE
# ==========================================================

st.header("Category Performance")

category_summary = (
    df.groupby("category")
    .agg(
        total_sales=("sales", "sum"),
        total_profit=("profit", "sum")
    )
)

category_summary["profit_margin_pct"] = (
    category_summary["total_profit"]
    /
    category_summary["total_sales"]
) * 100

fig = plot_category_profit_margin(
    category_summary
)

st.pyplot(fig)

st.caption(
    "Furniture generates substantial sales but significantly lower profit margins than Technology and Office Supplies."
)

st.divider()


# ==========================================================
# DISCOUNT ANALYSIS
# ==========================================================

st.header("Discount vs Profitability")

discount_analysis = analyze_discount_bands(
    df
)

fig = plot_discount_band_profitability(
    discount_analysis
)

st.pyplot(fig)

st.caption(
    "Profitability declines sharply beyond roughly 30% discount, supporting findings from the profitability analysis."
)

st.divider()


# ==========================================================
# CUSTOMER OVERVIEW
# ==========================================================

st.header("Customer Overview")

customer_df = customer_metrics(df)

customer_summary = (
    customer_df[
        [
            "total_sales",
            "total_profit",
            "order_count",
            "total_quantity"
        ]
    ]
    .describe()
)

st.subheader(
    "Customer Summary Statistics"
)

st.dataframe(
    customer_summary,
    use_container_width=True
)

st.divider()


# ==========================================================
# MACHINE LEARNING RESULTS
# ==========================================================

st.header("Machine Learning Summary")

st.markdown(
    """
### K-Means Customer Segmentation

Four customer segments were identified:

- VIP Customers
- Loyal High-Volume Customers
- Core Customers
- Low-Value Customers

### Profit Prediction

Random Forest regression identified:

- Sales
- Discount

as the most important drivers of profitability.

### Profitability Classification

Logistic Regression achieved:

- Accuracy: 93.3%
- Precision: 92.5%
- Recall: 99.8%
- F1 Score: 96.0%
"""
)

st.divider()


# ==========================================================
# KEY FINDINGS
# ==========================================================

st.header("Key Findings & Recommendations")

st.markdown(
    """
### Key Findings

✅ Discounts above approximately 30% are frequently associated with losses.

✅ Furniture is the weakest-performing category.

✅ Tables consistently emerge as the largest profit-destroying sub-category.

✅ Regional profitability differs significantly.

✅ Customer segments exhibit similar profitability patterns.

✅ Shipping performance has little impact on profitability.

---

### Recommendations

1. Review discount policies exceeding 30%.

2. Investigate Furniture pricing and cost structures.

3. Prioritise improvements within Tables, Bookcases, and Furnishings.

4. Focus profitability improvement efforts on the Central region.

5. Continue investing in high-margin Technology products.
"""
)

st.success(
    "Superstore Analytics Project Completed"
)