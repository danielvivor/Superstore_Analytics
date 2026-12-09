# Superstore Performance Analytics: Business Requirements (v2)

*Revised version. Changes from v1: defined terms, measurable acceptance criteria, traceability to notebooks and dashboard pages, explicit limitations, priorities, and added analytical requirements.

## 1. Project Overview

The Superstore dataset contains historical sales transactions across products, regions, customer segments and shipping methods. This project builds a Business Intelligence and analytics solution that combines exploratory analysis, statistical validation, machine learning and an interactive dashboard to support evidence-based decisions.

The project goes beyond reporting. Business assumptions are tested statistically (with effect sizes, not only p-values), confounders such as product mix are controlled for, and predictive models are held to stated minimum standards.

## 2. Business Objectives

1. Understand the relationship between discounting and profitability, controlling for product mix.
2. Identify high-performing and underperforming regions.
3. Determine which categories, sub-categories and products drive or destroy profit.
4. Evaluate customer segment performance and discount responsiveness.
5. Assess the effect of shipping mode and shipping speed on profit.
6. Identify statistically significant, practically meaningful factors influencing profit.
7. Identify loss-making order lines before they occur, using a classification model.
8. Discover behavioural customer clusters using RFM-based clustering.
9. Describe order trends and seasonality over time.

## 3. Data

| Grain | One row = one **order line** (a product within an order) |
| --- | --- |
| Item | Requirement |
| Source | Sample Superstore dataset, `data/superstore.csv` (state source and version in the README) |
| Size and period | Row count, date range and currency to be recorded in the EDA notebook and README |
| Data dictionary | Required in the README: every column, type, meaning and units |
| Reproducibility | Fixed random seeds, pinned `requirements.txt`, all shared logic in `src/` |

## 4. Definitions

All notebooks and the dashboard must use these definitions.

| Term | Definition |
| --- | --- |
| Order line | One row in the dataset. |
| Order | A distinct `order_id`; may contain several order lines. |
| Loss-making line | An order line with `profit < 0`. |
| Profitable line | An order line with `profit > 0`. Lines with `profit == 0` are reported separately and excluded from classification. |
| Profit margin | `sum(profit) / sum(sales)` at the aggregation level shown. Never an average of line-level margins. |
| Consistently loss-making product | A product with negative total profit **and** at least 50% of its lines loss-making, with a minimum of 5 lines. |
| Underperforming region | A region whose profit margin is below the company-wide margin and whose difference is supported by the statistical tests in R-STAT-02. |
| Profitability deterioration threshold | The lowest discount level (or band) at which total profit becomes negative **and** stays negative at all higher levels. Band averages and exact-level totals are both reported, and the headline figure comes from this definition.  |
| Customer segment | The dataset's Consumer / Corporate / Home Office field. |
| Behavioural cluster | A group found by K-Means on customer-level behaviour. Never called a "segment", to avoid confusion. |
| Significance level | α = 0.05, with effect sizes reported next to every p-value. |

## 5. Stakeholders and Key Questions

Each question has an ID used in the traceability matrix (section 9).

**Executive Leadership**

- **EX-1** Is the business profitable overall?
- **EX-2** Which areas require intervention?
- **EX-3** What are the main drivers of profitability?

**Sales Management**

- **SM-1** Do discounts increase or reduce profitability?
- **SM-2** At what discount level does profitability deteriorate?
- **SM-3** Is the discount-profit relationship statistically significant and how large is it, after controlling for product mix?
- **SM-4** Are some customer segments more responsive to discounts than others?

**Regional Managers**

- **RM-1** Which regions generate the highest sales and the highest profit?
- **RM-2** Which regions underperform, and which pairs of regions actually differ?

**Product Managers**

- **PM-1** Which categories and sub-categories contribute the most profit?
- **PM-2** Which products are consistently loss-making?
- **PM-3** Which products should be promoted or reviewed?

**Customer Analysis**

- **CU-1** Which customer segments contribute the most profit, in total and per customer?
- **CU-2** What behavioural clusters exist, and how valuable is each?

**Operations Managers**

- **OP-1** Which ship modes generate the highest profit margin?
- **OP-2** Is shipping speed related to profit?
- **OP-3** How do order volume and profit change over time?

## 6. Scope

**In scope:** Sales, Profit, Discount, Quantity, Category, Sub-Category, Product, Region, Customer Segment, Ship Mode, order trends over time, customer behaviour.

**Out of scope:** inventory levels, supplier performance, customer churn prediction, external market data, competitor pricing, supply chain optimisation.

## 7. Assumptions and Limitations

- The dataset has **no cost data and no shipping cost**. Shipping analysis can assess profit by ship mode and shipping time, but cannot measure the cost of shipping itself. The "financial impact" of shipping methods is therefore assessed only through profit and margin.
- Profit is given per line; the drivers of profit (cost of goods, margins by product) are not observable.
- The data covers a single historical period for one fictional company. Findings describe the data and are not forecasts.
- Statistical association is not causation. Discounts may be applied to products that are already low-margin, so discount effects are reported with and without controls for sub-category.
- Row-level observations from the same customer or order are not fully independent. Tests treat lines as independent as a simplification and this is stated in the results.

## 8. Analytical Requirements

### 8.1 Exploratory Data Analysis (Notebook 01)

- **R-EDA-01** Data quality assessment: shape, types, missing values, duplicates, negative or zero shipping times, invalid discounts.
- **R-EDA-02** Descriptive statistics and distributions for sales, profit, discount, quantity and days to ship, including skewness.
- **R-EDA-03** Outlier detection with a stated rule (IQR) and a count of flagged lines. Outliers are not removed unless justified.
- **R-EDA-04** Correlation analysis using both Pearson and Spearman, with the reason for any difference.
- **R-EDA-05** Record the unit of analysis, row count, date range and order-line vs order counts.

### 8.2 Business Analytics (Notebooks 02 to 06)

- **R-DISC-01** Profit by exact discount level and by discount band; both tables shown.
- **R-DISC-02** Deterioration threshold reported using the definition in section 4.
- **R-DISC-03** Discount vs profit by sub-category, to show where the effect is concentrated.
- **R-DISC-04** Spearman correlation or binned analysis as the primary measure, since discount and profit are skewed.
- **R-REG-01** Sales, profit and margin by region; high-sales, low-profit patterns flagged.
- **R-REG-02** Region × category profit, to show whether regional gaps come from product mix.
- **R-PROD-01** Category and sub-category sales, profit and margin.
- **R-PROD-02** List of consistently loss-making products using the section 4 definition.
- **R-PROD-03** Products suggested for promotion (high margin, adequate volume) and for review (low margin or loss-making).
- **R-SEG-01** Segment sales, profit, margin, and per-customer values.
- **R-SEG-02** Segment × discount analysis: average discount, and profit by discount band, for each segment.
- **R-SHIP-01** Profit, margin and loss rate by ship mode.
- **R-SHIP-02** Relationship of days to ship with profit, and ship mode with profit, reported separately.
- **R-TIME-01** Monthly and yearly sales, profit and order trends, with seasonality noted (Notebook 12).

### 8.3 Statistical Analysis (Notebook 07 and extensions)

- **R-STAT-01** Discount vs profit: Spearman correlation with confidence interval, plus an effect size.
- **R-STAT-02** Regions: Kruskal-Wallis with an effect size (epsilon-squared), followed by Dunn's post-hoc test with multiple-comparison correction. The same procedure applies to customer segments and ship modes.
- **R-STAT-03** Multivariate model: profit (or margin) regressed on discount with controls for sub-category, region, segment and ship mode, to show whether discount keeps an effect after controlling for product mix.
- **R-STAT-04** Normality is assessed on full groups using a method appropriate for the sample size (histograms and Q-Q plots in addition to tests); a 500-row sample for Shapiro-Wilk is not sufficient evidence by itself.
- **R-STAT-05** Every test states hypotheses, test choice, statistic, p-value, effect size and a one-line business interpretation.

### 8.4 Machine Learning (Notebooks 08 to 11)

**Behavioural clustering (Notebook 08)**

- **R-ML-01** Customer-level features follow **RFM**: **R**ecency (days since last order relative to a fixed reference date), **F**requency (distinct orders) and **M**onetary value (sales and profit).
- **R-ML-02** Skewed features are log-transformed or otherwise handled, then scaled.
- **R-ML-03** The number of clusters is justified with both the elbow method and silhouette score.
- **R-ML-04** Each cluster is profiled and named, and cluster stability is checked across several seeds.

**Profit regression (Notebooks 09 and 11)**

- **R-ML-05** Targets are profit margin (primary) and profit (secondary). Raw profit is dominated by sales, so a margin target avoids a mechanical result.
- **R-ML-06** Features are known before the order is finalised: sales, quantity, discount, category, sub-category, region, segment, ship mode. Features derived from profit are not allowed.
- **R-ML-07** Baselines are reported: predict the mean, and a linear model. The Random Forest must beat both on the test set, and cross-validated scores are reported.
- **R-ML-08** Permutation importance (and SHAP if feasible) is used instead of impurity importance alone.
- **R-ML-09** If the target R² is not reached, the notebook states this plainly and explains the limits of the available features; it does not hide the result.

**Loss classification (Notebook 10)**

- **R-ML-10** The **positive class is loss-making (profit < 0)**.
- **R-ML-11** Features include category, sub-category, region, segment and ship mode, alongside discount, sales and quantity. Numeric features are scaled before reading coefficients.
- **R-ML-12** Reported metrics: precision, recall and F1 for the loss class, PR-AUC, ROC-AUC, and a confusion matrix, compared with a majority-class baseline.
- **R-ML-13** A decision threshold is chosen explicitly, with the precision/recall trade-off shown.
- **R-ML-14** Stratified split plus cross-validation, with a fixed seed.

## 9. Acceptance Criteria

The project succeeds if all **Must** items pass. Numeric targets are starting points to be adjusted once baselines are known.

| ID | Criterion | Priority |
| --- | --- | --- |
| AC-1 | All terms in section 4 are used consistently in notebooks, `src/` and the dashboard. | Must |
| AC-2 | A ranked list of consistently loss-making products is produced and exported. | Must |
| AC-3 | Discount threshold is reported under the section 4 definition, with both band and exact-level views. | Must |
| AC-4 | Discount effect is estimated with and without product-mix controls, and the difference is explained. | Must |
| AC-5 | Every hypothesis test reports effect size and, where there are more than two groups, a post-hoc result. | Must |
| AC-6 | Segment × discount analysis answers SM-4. | Must |
| AC-7 | Loss classifier reaches loss-class recall ≥ 0.60 and precision ≥ 0.60 on the test set, and beats the majority baseline. | Must |
| AC-8 | Regression model beats the mean and linear baselines on cross-validated RMSE, or the shortfall is documented. | Must |
| AC-9 | Clusters are justified with silhouette and elbow, and each is named and profiled. | Should |
| AC-10 | Order trends and seasonality are shown. | Should |
| AC-11 | Dashboard filters drive all numbers and captions; no stale static claims. | Must |
| AC-12 | Every notebook ends with Key Findings, Limitations and Recommendations, tied to question IDs. | Must |

## 10. Traceability Matrix

| Question | Notebook | Dashboard page | Acceptance |
| --- | --- | --- | --- |
| EX-1, EX-2 | 01, 03, 04 | Executive Summary | AC-11 |
| EX-3 | 07, 09, 11 | Drivers | AC-4, AC-8 |
| SM-1, SM-2 | 02 | Discounts | AC-3 |
| SM-3 | 07, 11 | Discounts, Statistics | AC-4, AC-5 |
| SM-4 | 05 | Customers | AC-6 |
| RM-1, RM-2 | 03, 07 | Regions | AC-5 |
| PM-1, PM-2, PM-3 | 04 | Products | AC-2 |
| CU-1 | 05 | Customers | AC-5 |
| CU-2 | 08 | Customers | AC-9 |
| OP-1, OP-2 | 06, 07 | Shipping | AC-5 |
| OP-3 | 12 | Trends | AC-10 |
| Loss prediction | 10 | Models | AC-7 |

## 11. Deliverables

**Documentation:** Business Requirements Document (this file), user stories, dashboard wireframe, findings and recommendations, technical documentation, README with data dictionary.

**Notebooks:**

| # | Notebook | Status |
| --- | --- | --- |
| 01 | Data exploration | Revise |
| 02 | Discount vs profitability | Revise |
| 03 | Regional performance | Revise |
| 04 | Product category analysis | Revise |
| 05 | Customer segment analysis | Revise |
| 06 | Shipping analysis | Revise |
| 07 | Statistical hypothesis testing | Revise |
| 08 | Customer clustering (RFM K-Means) | Revise |
| 09 | Profit prediction (Random Forest) | Revise |
| 10 | Loss-making classification | Revise |
| 11 | Advanced profit modelling and multivariate analysis | Build (currently empty) |
| 12 | Order trends and seasonality | New |

**Dashboard (Streamlit):** Executive Summary, Regions, Products, Discounts, Customers, Shipping, Trends, Statistics, Models. All captions and key numbers are computed from the filtered data.

**Model outputs:** clustering model, regression model, loss classifier, each with saved metrics and a short model card.

## 12. Non-Functional Requirements

- Reusable logic lives in `src/`; notebooks call it rather than redefine it.
- Notebooks run top to bottom without manual edits, using fixed seeds.
- Every notebook starts with its business question and ends with findings, limitations and recommendations.
- Charts have titles, labelled axes and units.
- Functions have docstrings and, where practical, small tests.

## 13. Revision Plan

Notebooks and source files will be revised in order, starting with Notebook 01 and the `src/` files it depends on (`data_processing.py`, `analysis.py`). Each revision will cite the requirement IDs it addresses.
