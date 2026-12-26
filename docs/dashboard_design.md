# Dashboard Design Notes

How the Streamlit dashboard (`streamlit_app.py`) is laid out and the rules it follows. Requirements: R-DASH-01 to 08 in [business_requirements.md](business_requirements.md). Stories: [user_stories.md](user_stories.md).

## Layout

Every page uses the same frame, so users learn it once.

```
+----------------------+--------------------------------------------+
| SIDEBAR              |  Page title                                |
|                      |                                            |
|  Page selector       |  [KPI] [KPI] [KPI] [KPI] [KPI]             |
|  ------------------  |   value + change vs previous year          |
|  Filters             |                                            |
|   Date range         |  +--------------------+ +----------------+ |
|   Region             |  |  Main chart        | |  Table         | |
|   Category           |  |                    | |  [Download CSV]| |
|   Segment            |  +--------------------+ +----------------+ |
|                      |                                            |
|                      |  Caption: generated sentence(s) that state |
|                      |  what the filtered data shows              |
+----------------------+--------------------------------------------+
```

## Pages

| # | Page | Question it answers | Filters apply? |
|---|---|---|---|
| 1 | Executive Summary | Is the business making money, and is it improving? | Yes |
| 2 | Regions | Which regions and categories earn or lose money? | Yes |
| 3 | Products | Which products consistently lose money? | Yes |
| 4 | Discounts | Where does discounting stop paying? | Yes |
| 5 | Customers | Which segments and behavioural clusters matter? | Yes |
| 6 | Shipping | Does shipping mode relate to speed and profit? | Yes |
| 7 | Trends | What are the trend, seasonality and drivers of change? | Yes |
| 8 | Statistics | Which differences are statistically supported? | Yes |
| 9 | Models | How well do the models predict, and how sure are we? | **No**, reads the saved report |
| 10 | About the data | What data is this, and how clean is it? | Shows full dataset |

## Design rules

1. **Logic is separate from display.** All calculations live in `dashboard_logic.py` and are unit tested without Streamlit. `streamlit_app.py` only fetches, caches and draws.
2. **Captions come from the data.** Text is generated from the filtered numbers, so it never contradicts the chart and never goes stale.
3. **Small groups are not judged.** A group under the minimum size shows "Too few … to judge" instead of a status (minimums: 30 lines, customers or orders; 5 lines per product; 60 customers for clusters).
4. **Uncertainty is shown.** Margins and comparisons carry 95% intervals; "underperforming" means the whole interval is below the benchmark.
5. **Margin is a ratio of sums**, never an average of line margins.
6. **Changes compare with the previous year** in the filtered data; where there is no previous year, no change is shown.
7. **Money is formatted consistently**, including negatives.
8. **Tables can be downloaded** as CSV.
9. **The Models page does not follow the filters** because the model was trained once on the full data. The page says so.
10. **Heavy work is cached** so changing a filter feels instant.

## Colour and charts

- One shared theme (seaborn whitegrid) for notebooks and dashboard, from `visualisations.py`.
- Charts are built by shared plotting functions, so a notebook figure and a dashboard figure look the same.
- Loss and profit use a consistent direction: below zero is highlighted with a zero line.

## Known limits

- Tested on synthetic data, plus one real screenshot of the Executive Summary. Pages 2–10 should be checked on the real data before the screenshots go into the README.
- The page logic is tested, but Streamlit rendering itself is not covered by automated tests.
- No logins, saved views or export of the full report.
