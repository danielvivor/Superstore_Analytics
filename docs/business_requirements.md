# Business Requirements Document: Superstore Profitability Analytics

**Version 3** (supersedes v2). Describes the project as built.

## Revision history

| Version | Summary |
|---|---|
| v1 | Original requirements. |
| v2 | Terminology fixed (order line vs order, margin definition, loss-making rule); statistical standards added (α, effect sizes). |
| v3 | Updated to match the built project: time-based validation, leakage safeguards, uncertainty on model comparisons, multiple-testing correction, trends and seasonality, 10-page dashboard, traceable acceptance criteria. |

### What changed from v2
- Model validation is **time-based** (final year held out), not random.
- Leakage safeguards are explicit requirements and are tested.
- Model comparisons must report **uncertainty**, not just point scores.
- Multiple comparisons are corrected (**Holm**), and non-independence of rows is handled (customer-clustered errors, customer resampling).
- New requirements for trends, seasonality, products, shipping and the dashboard.
- Acceptance criteria now have a "Verified by" column; AC-13 to AC-15 are new.
- Eight open decisions are listed in section 14.

## 1. Purpose and scope

Identify where Superstore makes and loses money, why, and what to do about it. Deliver reproducible analysis (12 notebooks), a tested `src/` library, a Streamlit dashboard and documentation.

**Data grain:** one row = one **order line** (a product within an order). An **order** is a set of lines sharing `order_id`.

## 2. Operational definitions

| Term | Definition |
|---|---|
| Loss-making line | `profit < 0`. Zero-profit lines are excluded from classification. |
| Profit margin | `sum(profit) / sum(sales)`. Never an average of line margins. |
| Consistently loss-making product | Negative total profit AND ≥ 50% of lines losing AND ≥ 5 lines. |
| Discount deterioration threshold | Lowest discount level where total profit is negative and stays negative at all higher levels. |
| Underperforming / outperforming | 95% bootstrap interval of margin entirely below / above the selection margin. |
| Too few to judge | < 30 lines (groups), < 30 customers, < 30 orders; products need ≥ 5 lines; clusters need ≥ 60 customers. |
| Behavioural cluster | Output of K-Means on RFM-style features. Distinct from the given `segment` column ("customer segment"). |
| Dependable seasonality | Permutation p < 0.05 AND year-to-year consistency ≥ 0.5. |
| Expedited shipping | Any ship mode other than Standard Class. |
| Complete month | Judged from the full dataset, not the filtered view. |
| Significance | α = 0.05, always reported with an effect size; Holm correction across families of tests. |

## 3. Data requirements

| ID | Requirement |
|---|---|
| R-DATA-01 | Load the CSV (Windows-1252 encoding) and standardise column names. |
| R-DATA-02 | Parse dates; derive `days_to_ship` and `is_loss_making`. |
| R-DATA-03 | Detect duplicates **ignoring `row_id`**; report the count; allow keeping them. |
| R-DATA-04 | Validate missing values, negative shipping times and summary statistics. |
| R-DATA-05 | A data dictionary documents every column and derived field and is checked against the code by a test. |
| R-DATA-06 | **Optional database source.** When `DATABASE_URL` is set, the raw order lines are read from a PostgreSQL table instead of the CSV; the cleaned data must be identical either way. If the database cannot be used the dashboard falls back to the CSV and says so. The CSV remains the default. |

## 4. Analysis requirements

**Profitability and regions**

| ID | Requirement |
|---|---|
| R-EDA-01 | Overall KPIs: sales, profit, margin, loss-making share, average discount. |
| R-REG-01 | Margin by region, state and category with bootstrap intervals. |
| R-REG-02 | Sales share vs profit share by group. |
| R-PROD-01 | Rank products and sub-categories by profit and loss. |
| R-PROD-02 | Identify consistently loss-making products. |
| R-PROD-03 | Quantify loss concentration. |
| R-PROD-04 | Products with too few lines are labelled, not ranked. |

**Discounts**

| ID | Requirement |
|---|---|
| R-DISC-01 | Profit and margin by discount level and band. |
| R-DISC-02 | Find the deterioration threshold (definition above). |
| R-DISC-03 | Estimate the discount effect **controlling** for category, region and segment, with customer-clustered standard errors. |
| R-DISC-04 | Compare low vs high discount margin with intervals. |

**Customers**

| ID | Requirement |
|---|---|
| R-CUST-01 | Segment overview with intervals from customer resampling. |
| R-CUST-02 | Segment response to discounts. |
| R-CUST-03 | Behavioural clusters (RFM, K-Means), named and given an action. |

**Shipping and time**

| ID | Requirement |
|---|---|
| R-SHIP-01 | Order-level shipping performance by mode. |
| R-SHIP-02 | Shipping mode vs profit relationships, with effect sizes. |
| R-SHIP-03 | Expedited vs standard comparison (definition above). |
| R-TIME-01 | Monthly series, year-over-year and growth. |
| R-TIME-02 | Seasonality via permutation test and consistency measure. |
| R-TIME-03 | Trend with block-bootstrap interval, estimated jointly with month effects. |
| R-TIME-04 | Profit change decomposed into sales effect and margin effect. |

## 5. Statistical requirements

| ID | Requirement |
|---|---|
| R-STAT-01 | Spearman correlation as primary, with Fisher-z interval. |
| R-STAT-02 | Kruskal-Wallis with epsilon-squared; Dunn post-hoc. |
| R-STAT-03 | Bootstrap intervals for margins and means. |
| R-STAT-04 | Report effect sizes with every p-value. |
| R-STAT-05 | State assumptions and limits of each test. |
| R-STAT-06 | Holm correction for families of comparisons. |
| R-STAT-07 | Handle non-independence of lines within customers (clustered errors or customer resampling). |

## 6. Machine learning requirements

| ID | Requirement |
|---|---|
| R-ML-01 | Regression target: profit **margin** (primary). |
| R-ML-02 | Models: Random Forest, HistGradientBoosting; logistic regression for loss classification. |
| R-ML-03 | Preprocessing is inside a pipeline (no fit on test data). |
| R-ML-04 | Order-grouped splits so lines of one order never straddle train and test. |
| R-ML-05 | Loss classification threshold is chosen on out-of-fold or validation predictions only. |
| R-ML-06 | History features use strictly earlier orders. Profit-derived history is a **separate feature group**, reported separately. *Proposed amendment pending evidence:* adopt it only if the improvement's CI excludes zero and is ≥ 2%. |
| R-ML-07 | Report RMSE, MAE and R² (regression); precision, recall, F1 and PR curves (classification). |
| R-ML-08 | Compare against a naive baseline. |
| R-ML-15 | **Time-based validation:** the final year is the test set; expanding-window year folds for tuning. |
| R-ML-16 | **Leakage safeguards:** no target-derived or same-order features; guarded by automated tests. |
| R-ML-17 | **Uncertainty:** bootstrap intervals on RMSE differences and on precision/recall. |
| R-ML-18 | Model results are saved to `outputs/model_report.json` by `scripts/train_models.py`. |

## 7. Dashboard requirements

| ID | Requirement |
|---|---|
| R-DASH-01 | Ten pages: Executive Summary, Regions, Products, Discounts, Customers, Shipping, Trends, Statistics, Models, About the data. |
| R-DASH-02 | Global filters (date, region, category, segment) applied consistently. |
| R-DASH-03 | KPIs show change vs the previous year. |
| R-DASH-04 | Captions are generated from the filtered data, not hard-coded. |
| R-DASH-05 | Groups below the minimum size show "Too few … to judge". |
| R-DASH-06 | Tables are downloadable as CSV. |
| R-DASH-07 | Business logic lives in `dashboard_logic.py`, separate from Streamlit, and is unit tested. |
| R-DASH-08 | The Models page reads the saved JSON report and states that it ignores the filters. |

## 8. Acceptance criteria

| ID | Criterion | Verified by |
|---|---|---|
| AC-1 | Cleaning reports duplicates ignoring `row_id`. | Tests, notebook 01 |
| AC-2 | Margin is always a ratio of sums. | Tests |
| AC-3 | Loss-making and zero-profit lines handled as defined. | Tests |
| AC-4 | Region and category results carry bootstrap intervals. | Notebooks 03–04, dashboard |
| AC-5 | Discount threshold follows the definition. | Tests, notebook 02 |
| AC-6 | Controlled discount effect reported with clustered errors. | Notebooks 02, 07 |
| AC-7 | Model comparison uses the later period and reports intervals. | Notebooks 09–11 |
| AC-8 | Loss classifier threshold chosen without test data, with precision/recall intervals. | Notebook 10 |
| AC-9 | Clusters are named and actionable. | Notebook 08 |
| AC-10 | Small groups are never labelled under/outperforming. | Dashboard tests |
| AC-11 | Seasonality rule applied as defined. | Notebook 12, tests |
| AC-12 | Data dictionary matches the code. | `test_data_dictionary.py` |
| AC-13 | Leakage tests pass (and fail when a leak is introduced). | `test_features.py` |
| AC-14 | Holm correction applied to test families. | Notebook 07, tests |
| AC-15 | Dashboard logic tested without Streamlit; all 10 pages render on real data. | Tests, manual check |
| AC-16 | Data cleaned from the database equals data cleaned from the CSV; a database failure falls back to the CSV with a visible notice and no password shown. | `test_database.py` |

## 9. Traceability

| Requirement group | Notebook | Library module | Dashboard page |
|---|---|---|---|
| R-DATA | 01 | `data_processing` | About the data |
| R-DISC | 02 | `analysis` | Discounts |
| R-REG | 03 | `analysis` | Regions |
| R-PROD | 04 | `analysis` | Products |
| R-CUST | 05, 08 | `analysis` | Customers |
| R-SHIP | 06 | `analysis` | Shipping |
| R-STAT | 07 | `analysis` | Statistics |
| R-ML | 09, 10, 11 | `modeling`, `features`, `model_reports` | Models |
| R-TIME | 12 | `analysis` | Trends |
| R-DASH | n/a | `dashboard_logic`, `visualisations` | All |

## 10. Deliverables

| Deliverable | Status |
|---|---|
| Notebooks 01–12 | Built; run on real data to confirm results |
| Optional PostgreSQL source (`database.py`, `load_database.py`, `docker-compose.yml`) | Built; logic tested on SQLite, PostgreSQL connection checked by hand |
| `src/` library | Built, 130 tests passing (on synthetic data) |
| Streamlit dashboard (10 pages) | Built; Executive Summary confirmed on real data |
| `scripts/train_models.py` and `model_report.json` | Built; run on real data |
| README, requirements, data dictionary, this BRD | Done |

## 11. Non-functional requirements

- Reproducible: pinned minimum versions in `requirements.txt`; fixed random seeds.
- Tests runnable with `python -m pytest`; tests fail on any warning.
- Currency shown consistently; no hard-coded findings in captions.
- Notebooks run top to bottom without manual edits.

## 12. Assumptions and limits

- Data covers 2014–2017; results describe the past and are not forecasts.
- Rows are not independent (customers repeat); handled per R-STAT-07.
- Correlation and model results are associations, not causal effects.

## 13. Out of scope

Forecasting, pricing optimisation, deployment to production, external data, user authentication.

## 14. Open decisions

1. **R-ML-06 amendment:** adopt profit-derived history features only if the evidence rule is met.
2. **Benchmarks:** R² = 0.30; recall and precision 0.60.
3. **Promote/review cut-offs** for products and clusters.
4. **Minimum sizes** (30 / 5 / 60) are working values.
5. **Practical segment gap:** 1 percentage point per +10 points of discount.
6. **Expedited** = any mode other than Standard Class.
7. **Seasonality rule:** p < 0.05 and consistency ≥ 0.5.
8. **Currency** and its display.
