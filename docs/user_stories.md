# User Stories

Who uses this project, what they need, and where it is delivered. Each story links to the requirement IDs in [business_requirements.md](business_requirements.md) and to the dashboard page or notebook that answers it.

## Personas

| Persona | Role | What they care about |
|---|---|---|
| **Dana**, Sales Director | Owns revenue and regional targets | Which regions and categories make money, and which lose it |
| **Marco**, Pricing Manager | Sets discount policy | Where discounts start destroying profit |
| **Priya**, Customer Marketing Lead | Runs retention and campaigns | Which customers are worth keeping, and how they respond to discounts |
| **Sam**, Operations Manager | Runs shipping and fulfilment | Shipping speed by mode, and whether fast shipping costs profit |
| **Lee**, Finance Analyst | Plans and forecasts | Trends, seasonality, and what drove profit change |
| **Alex**, Data Analyst (maintainer) | Maintains the code | Reproducible, tested analysis they can trust and extend |

## Executive overview

| ID | Story | Delivered by | Requirements |
|---|---|---|---|
| US-01 | As Dana, I want headline sales, profit, margin and loss-making share with change versus last year, so I can see in seconds whether the business is improving. | Dashboard: Executive Summary | R-EDA-01, R-DASH-03 |
| US-02 | As Dana, I want to filter by date, region, category and segment, so that every page answers my question about my part of the business. | Dashboard: sidebar filters | R-DASH-02 |
| US-03 | As Dana, I want written takeaways generated from the filtered data, so I don't have to interpret every chart myself. | Dashboard: captions | R-DASH-04 |

## Regions and products

| ID | Story | Delivered by | Requirements |
|---|---|---|---|
| US-04 | As Dana, I want margin by region, state and category with uncertainty, so I only act on differences that are real. | Dashboard: Regions; Notebook 03 | R-REG-01, AC-4 |
| US-05 | As Dana, I want to see sales share against profit share, so I can spot groups that sell a lot but earn little. | Dashboard: Regions | R-REG-02 |
| US-06 | As Dana, I want a list of products that consistently lose money, so I can decide which to reprice, rework or drop. | Dashboard: Products; Notebook 04 | R-PROD-02, R-PROD-03 |
| US-07 | As Dana, I want groups with too little data labelled "too few to judge", so I'm not misled by tiny samples. | Dashboard: all group tables | R-PROD-04, R-DASH-05, AC-10 |
| US-08 | As Dana, I want to download any table as CSV, so I can share it or continue in Excel. | Dashboard: download buttons | R-DASH-06 |

## Discounts

| ID | Story | Delivered by | Requirements |
|---|---|---|---|
| US-09 | As Marco, I want profit and margin by discount level, so I can see where discounting stops paying. | Dashboard: Discounts; Notebook 02 | R-DISC-01 |
| US-10 | As Marco, I want the discount level beyond which total profit stays negative, so I can set a maximum discount. | Dashboard: Discounts | R-DISC-02, AC-5 |
| US-11 | As Marco, I want the discount effect separated from product mix and region, so I know discounts themselves cause the loss and it is not just the products that get discounted. | Dashboard: Discounts; Notebook 07 | R-DISC-03, AC-6 |

## Customers

| ID | Story | Delivered by | Requirements |
|---|---|---|---|
| US-12 | As Priya, I want segment comparisons with intervals, so I don't over-read small gaps between segments. | Dashboard: Customers; Notebook 05 | R-CUST-01 |
| US-13 | As Priya, I want to know how each segment responds to discounts, so I can target promotions only where they work. | Dashboard: Customers | R-CUST-02 |
| US-14 | As Priya, I want named behavioural clusters each with a recommended action, so I can plan a campaign per group. | Dashboard: Customers; Notebook 08 | R-CUST-03, AC-9 |

## Shipping

| ID | Story | Delivered by | Requirements |
|---|---|---|---|
| US-15 | As Sam, I want shipping time by mode at order level, so a multi-line order counts once. | Dashboard: Shipping; Notebook 06 | R-SHIP-01 |
| US-16 | As Sam, I want to know whether expedited shipping relates to lower profit, so I can decide whether to promote it. | Dashboard: Shipping | R-SHIP-02, R-SHIP-03 |

## Trends and seasonality

| ID | Story | Delivered by | Requirements |
|---|---|---|---|
| US-17 | As Lee, I want monthly series and year-over-year growth, so I can see the trajectory. | Dashboard: Trends; Notebook 12 | R-TIME-01 |
| US-18 | As Lee, I want to know whether seasonality is dependable, so I plan stock and staffing only around patterns that repeat. | Dashboard: Trends | R-TIME-02, AC-11 |
| US-19 | As Lee, I want a trend estimate with an interval, so I know whether growth is genuinely positive. | Dashboard: Trends | R-TIME-03 |
| US-20 | As Lee, I want profit change split into a sales effect and a margin effect, so I know whether we grew or got more efficient. | Dashboard: Trends | R-TIME-04 |

## Statistics and models

| ID | Story | Delivered by | Requirements |
|---|---|---|---|
| US-21 | As Alex, I want every test reported with an effect size and corrected for multiple comparisons, so conclusions don't rest on p-values alone. | Dashboard: Statistics; Notebook 07 | R-STAT-04, R-STAT-06, AC-14 |
| US-22 | As Dana, I want a model that flags order lines likely to lose money, with honest precision and recall, so I can review risky deals before they ship. | Dashboard: Models; Notebook 10 | R-ML-05, R-ML-07, AC-8 |
| US-23 | As Lee, I want margin predictions judged on a later period than they were trained on, so the accuracy I'm told is the accuracy I'd get in practice. | Dashboard: Models; Notebooks 09, 11 | R-ML-15, AC-7 |
| US-24 | As Alex, I want model comparisons to show uncertainty, so I don't pick a "better" model that is only luck. | Notebook 11 | R-ML-17 |

## Data trust and maintenance

| ID | Story | Delivered by | Requirements |
|---|---|---|---|
| US-25 | As Alex, I want duplicates, missing values and bad dates reported when data loads, so I know the data is sound before analysing it. | Notebook 01 | R-DATA-01 to 04 |
| US-26 | As Alex, I want a data dictionary that cannot silently drift from the code, so documentation stays correct. | `data_dictionary.md`, `test_data_dictionary.py` | R-DATA-05, AC-12 |
| US-27 | As Alex, I want tests that fail if a data leak is introduced, so model results stay trustworthy. | `test_features.py` | R-ML-16, AC-13 |
| US-28 | As Alex, I want the tests to run automatically on every push, so a broken change is caught immediately. | `.github/workflows/tests.yml` | NFR: tests |

## Out of scope (stories not served)

- "Forecast next year's sales" (no forecasting model is built).
- "Tell me the best price for product X" (no pricing optimisation).
- Multi-user logins or saved views in the dashboard.
