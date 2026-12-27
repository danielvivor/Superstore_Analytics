# Superstore Performance Analytics

An end-to-end analytics project on the Superstore retail dataset: exploratory analysis, business analysis, statistical testing, machine learning and an interactive dashboard, built to answer one question for several stakeholders:

> **Where does the business make and lose money, and how sure can we be?**

The emphasis is on conclusions that hold up. Every comparison reports an effect size and an interval, not just a p-value. Models are tested on a later period than they are trained on. Claims in the dashboard are generated from the filtered data, so they cannot go stale.

![Executive summary page of the dashboard](docs/images/dashboard-executive-summary.png)

*The dashboard's Executive Summary page. On the full data: 9,993 order lines, 5,009 orders, sales of about $2.30M and profit of about $286K (a 12.5% margin), with 18.7% of order lines losing money.*

## What it answers

| Stakeholder | Questions | Where |
|---|---|---|
| Executive leadership | Is the business profitable? Which areas need intervention? What drives profit? | Executive Summary, Notebooks 01 and 07 |
| Sales management | Do discounts reduce profit, and from what level? Does the effect survive comparing like with like? | Discounts page, Notebooks 02 and 07 |
| Regional managers | Which regions earn the most or least, and is it just product mix? | Regions page, Notebook 03 |
| Product managers | Which products are consistently loss-making, and which should be promoted or reviewed? | Products page, Notebook 04 |
| Customer analysis | Which segments matter, and what do behavioural clusters add? | Customers page, Notebooks 05 and 08 |
| Operations | Do ship modes or shipping speed affect profit? | Shipping page, Notebook 06 |
| Everyone | How have sales, profit and margin moved, and what is seasonal? | Trends page, Notebook 12 |
| Data science | Can profit and loss-making lines be predicted before an order ships? | Models page, Notebooks 09 to 11 |

The full requirements, with definitions, acceptance criteria and a traceability table, are in the business requirements document in `docs/`.

## How it is built

- **One set of definitions.** A row is an *order line*; an *order* is a distinct order ID. A *loss-making line* has profit below zero. *Profit margin* is total profit divided by total sales, never an average of line-level margins.
- **Uncertainty everywhere.** Margins carry bootstrap intervals; group comparisons use Kruskal-Wallis with effect sizes and Dunn's post-hoc test; several tests together are corrected with Holm's method. Groups with too little data are labelled "too few to judge" instead of being given a misleadingly narrow interval.
- **Right unit for each question.** Shipping is analysed per order, customer segments per customer, and a repeated-lines problem is checked by repeating tests on orders and customers.
- **Product mix is controlled for.** A raw discount-versus-profit correlation is compared with a regression that holds sub-category, region, segment and ship mode fixed, with errors clustered by customer.
- **Honest validation.** Models train on earlier years and are scored on the last year. Thresholds and model choices are made on validation years inside the training period, never on the test period.
- **Leakage tests.** History features (a product's earlier margin, a customer's earlier orders) use only strictly earlier orders, and tests prove that changing later data cannot change earlier features.
- **Logic is separated from display.** Calculations live in `src/` and are covered by tests; the notebooks and the dashboard call them.

## Project structure

```
.
├── data/                    superstore.csv (see "Data")
├── notebooks/               01 to 12, run in order
├── src/
│   ├── data_processing.py   load, clean and validate
│   ├── analysis.py          business and statistical analysis functions
│   ├── features.py          history features without leakage
│   ├── modeling.py          shared machine-learning helpers
│   ├── model_reports.py     one-off model training and results report
│   ├── dashboard_logic.py   the calculations behind each dashboard page
│   └── visualisations.py    reusable plots
├── scripts/train_models.py  trains once and saves outputs/model_report.json
├── tests/                   unit tests for the code in src/
├── outputs/                 generated results (model_report.json is committed)
├── docs/                    requirements and project documentation
└── streamlit_app.py         the dashboard
```

## Notebooks

| # | Notebook | Purpose |
|---|---|---|
| 01 | Data exploration | Data quality, distributions, outliers, correlations |
| 02 | Discount vs profitability | Profit by discount level, the deterioration threshold, discount by sub-category |
| 03 | Regional performance | Regions with intervals, post-hoc tests, mix versus rate |
| 04 | Product category analysis | Categories, sub-categories, consistently loss-making products, promote and review lists |
| 05 | Customer segment analysis | Per-customer segment results and discount responsiveness |
| 06 | Shipping analysis | Ship mode and speed at order level, expedited versus standard |
| 07 | Statistical hypothesis testing | All the tests with effect sizes, plus the controlled discount model |
| 08 | Behavioural clusters | K-Means on recency, frequency and monetary value |
| 09 | Profit prediction | Margin model against baselines, grouped validation |
| 10 | Profitability classification | Loss-making lines as the positive class, with a chosen threshold |
| 11 | Advanced profit prediction | Time-based validation, leakage-safe history features, gradient boosting, discount by segment interaction |
| 12 | Order trends and seasonality | Trend, seasonality and what drives changes in profit |

Each notebook ends with generated key findings, limitations and recommendations.

## Dashboard pages

Executive Summary, Regions, Products, Discounts, Customers, Shipping, Trends, Statistics, Models and About. Filters in the sidebar (region, category, segment, order year, discount range) apply to every page except Models, which shows results saved from a one-off training run.

## Getting started

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

**Data.** Place the Superstore CSV at `data/superstore.csv`. It is expected to have the usual columns (Row ID, Order ID, Order Date, Ship Date, Ship Mode, Customer ID, Segment, Region, Product ID, Category, Sub-Category, Product Name, Sales, Quantity, Discount, Profit and so on). Check the licence of your copy before publishing it.

**Run the dashboard.**

```bash
streamlit run streamlit_app.py
```

**Train the models for the Models page** (about a minute on the full data):

```bash
python scripts/train_models.py
```

**Run the notebooks.** Start Jupyter from the repository root and open `notebooks/01_data_exploration.ipynb`; the notebooks import from `src/` and read `../data/superstore.csv`.

**Run the tests.**

```bash
python -m pytest
```

## Findings

The headline results, with intervals and caveats, are in the **Key findings** cell at the end of each notebook and on the matching dashboard page. They are generated from the data, so they update if the data changes.

## Limitations

- The dataset has **no cost or shipping-cost information**, so the analysis can say where profit is low but not why.
- It covers a **single historical period** for one fictional company; findings describe the past and are not forecasts.
- Results are **associations**. Controlling for product mix, region, segment and ship mode compares like with like on those variables only.
- A few years of data limits how firmly seasonality and growth can be estimated; the analysis says when a pattern is not distinguishable from chance.

## Data and licence

The Superstore dataset is a sample dataset originally distributed with Tableau and widely available online. Add your chosen licence for the code here.

## Optional: PostgreSQL

The project runs from the CSV by default. To read the data from PostgreSQL instead, load it with `python scripts/load_database.py` and set `DATABASE_URL`; the dashboard then uses the database and says so on the About page. If the database is unavailable it falls back to the CSV with a visible warning. Setup, Docker option and troubleshooting: [docs/database.md](docs/database.md).

## Author

[Daniel Vivor] · [LinkedIn or portfolio link]
