# Data Dictionary

What each column means, where it comes from and how it is cleaned. The tables below are checked against the code by `tests/test_data_dictionary.py`, so a column added to the code without being documented here fails the test suite.

## Conventions

- **Order line**: one row of the dataset (one product within an order).
- **Order**: a distinct `order_id`. An order has one or more lines; ship mode, ship date and shipping time are the same for every line of an order.
- **Currency**: the file does not state one; the dashboard displays US dollars.
- **Discount** is a fraction between 0 and 1 (0.2 means 20% off), not a percentage.
- Column names below are the cleaned names. Cleaning lower-cases the raw headers and replaces spaces and hyphens with underscores (`Sub-Category` becomes `sub_category`).

## 1. Source columns

The 21 columns of the standard Superstore file, after cleaning.

| Column | Type | Meaning |
|---|---|---|
| `row_id` | integer | Unique row number in the raw file. Ignored when looking for duplicate order lines, because it is unique by construction. |
| `order_id` | text | Order identifier. Several lines can share one. |
| `order_date` | date | Date the order was placed. All trend analysis is by this date. |
| `ship_date` | date | Date the order shipped. |
| `ship_mode` | text | Shipping service chosen: Standard Class, Second Class, First Class or Same Day. |
| `customer_id` | text | Customer identifier. |
| `customer_name` | text | Customer name. Not used in any analysis. |
| `segment` | text | Customer segment: Consumer, Corporate or Home Office. Not to be confused with the behavioural clusters found by K-Means. |
| `country` | text | Country of the delivery address (the sample covers the United States). |
| `city` | text | City of the delivery address. |
| `state` | text | State of the delivery address. |
| `postal_code` | text | Postal code, kept as text so leading zeros survive; missing values are filled with `Unknown`. |
| `region` | text | Sales region: Central, East, South or West. |
| `product_id` | text | Product identifier. One identifier can carry more than one spelling of the product name, which is why products are grouped by identifier. |
| `category` | text | Product category: Furniture, Office Supplies or Technology. |
| `sub_category` | text | Product sub-category (17 in the standard file, for example Tables, Binders, Phones). Each belongs to one category. |
| `product_name` | text | Product description. |
| `sales` | decimal | Sales amount of the line, after discount. |
| `quantity` | integer | Units sold on the line. |
| `discount` | decimal | Discount applied to the line, as a fraction. Takes only a small set of values (for example 0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8). |
| `profit` | decimal | Profit of the line. Negative for a loss. The file has no cost information, so profit is taken as given and cannot be decomposed into price and cost. |

## 2. Columns added during cleaning

Added by `clean_data` in `src/data_processing.py`.

| Column | Type | Meaning |
|---|---|---|
| `days_to_ship` | integer | `ship_date` minus `order_date`, in days. Time to dispatch, not time to delivery, because the data has no delivery date. |
| `is_loss_making` | true or false | `profit < 0`. A line with exactly zero profit is not loss-making. |

## 3. Modelling columns

Added by `add_model_columns` in `src/modeling.py`.

| Column | Type | Meaning |
|---|---|---|
| `line_margin` | decimal | `profit / sales` for one line. Used as a modelling target only; reporting always uses the ratio of sums. |
| `list_price` | decimal | `sales / (quantity × (1 - discount))`, the implied price per unit before discount. Built from sales, quantity and discount only, so it is known when the order is placed and does not use profit. Missing if the denominator is not positive. |

## 4. History features

Added by `add_history_features` in `src/features.py`. Each uses only orders dated **strictly before** the line's order date; orders on the same date are excluded. A first-time product or customer has no history, and its values are missing, not zero (except the two counts, which are 0).

| Column | Uses profit? | Meaning |
|---|---|---|
| `prior_product_lines` | no | Number of earlier order lines of the same product. |
| `prior_product_avg_discount` | no | Average discount on those earlier lines. |
| `prior_product_margin` | yes | Total profit divided by total sales of those earlier lines. |
| `prior_product_loss_share` | yes | Share of those earlier lines that lost money. |
| `prior_customer_orders` | no | Number of earlier orders by the same customer. |
| `prior_customer_sales` | no | Total sales of the customer's earlier orders. |
| `prior_customer_avg_discount` | no | Average discount on the customer's earlier lines. |
| `prior_customer_margin` | yes | Total profit divided by total sales of the customer's earlier lines. |
| `days_since_last_order` | no | Days since the customer's previous order date. |

Features that use profit need a decision on the requirements: see the note on R-ML-06 in Notebook 11.

## 5. Order table

Built by `order_table` in `src/analysis.py`: one row per order, used wherever the order is the natural unit (shipping, order-level statistics). Attributes constant within an order are taken from its first line.

| Column | Type | Meaning |
|---|---|---|
| `order_date` | date | Date the order was placed. |
| `ship_mode` | text | Shipping service. |
| `region` | text | Region of the order. |
| `segment` | text | Customer segment. |
| `days_to_ship` | integer | Days from order to dispatch. |
| `lines` | integer | Number of order lines in the order. |
| `sales` | decimal | Total sales of the order. |
| `profit` | decimal | Total profit of the order. |
| `average_discount` | decimal | Mean discount across the order's lines. |
| `is_loss_making_order` | true or false | The order's total profit is below zero. Not the same as having a loss-making line. |

## 6. Customer table (RFM)

Built by `customer_rfm` in `src/analysis.py`: one row per customer, used for behavioural clustering and per-customer figures.

| Column | Type | Meaning |
|---|---|---|
| `segment` | text | The customer's segment (a customer belongs to one segment; Notebook 05 checks this). |
| `frequency` | integer | Number of distinct orders. |
| `lines` | integer | Number of order lines. |
| `quantity` | integer | Total units bought. |
| `monetary_sales` | decimal | Total sales. |
| `monetary_profit` | decimal | Total profit. |
| `average_discount` | decimal | Mean discount across the customer's lines. |
| `recency_days` | integer | Days from the customer's last order to a fixed reference date (by default the day after the last order in the data, so results do not depend on the run date). |
| `tenure_days` | integer | Days between the customer's first and last order. |
| `average_order_value` | decimal | `monetary_sales / frequency`. |
| `profit_margin_pct` | decimal | `monetary_profit / monetary_sales × 100`. |
| `loss_making_share_pct` | decimal | Percentage of the customer's lines with profit below zero. |

## 7. Monthly table

Built by `monthly_summary` in `src/analysis.py`: one row per calendar month between the first and last order, including months with no orders.

| Column | Type | Meaning |
|---|---|---|
| `orders` | integer | Distinct orders placed in the month. |
| `order_lines` | integer | Order lines in the month. |
| `customers` | integer | Distinct customers who ordered in the month. |
| `sales` | decimal | Total sales. |
| `profit` | decimal | Total profit. |
| `average_discount` | decimal | Mean discount across the month's lines. |
| `profit_margin_pct` | decimal | `profit / sales × 100` for the month; blank if there were no sales. |
| `loss_making_share_pct` | decimal | Percentage of the month's lines with profit below zero. |

## 8. Metric definitions

| Term | Definition |
|---|---|
| Profit margin | Total profit divided by total sales for the group or period shown. It is a ratio of sums, never an average of line-level margins. |
| Loss-making line | An order line with profit below zero. Lines with exactly zero profit are reported separately and left out of classification. |
| Consistently loss-making product | Negative total profit, at least 50% of its lines loss-making, and at least 5 lines. |
| Discount deterioration threshold | The lowest discount level at which total profit is negative and stays negative at every higher level. |
| Underperforming or outperforming group | The group's margin has a 95% bootstrap interval lying entirely below or above the overall margin. A group with too little data is labelled "too few to judge". |
| Expedited shipping | Any ship mode other than Standard Class (a working definition). |
| Complete month | A month the dataset covers fully. Months at the very start or end that are only partly covered are left out of trend analysis. |

## 9. Cleaning rules and data-quality checks

Cleaning (`clean_data`):

1. Headers are standardised.
2. Text columns are stripped of leading and trailing spaces.
3. Postal codes become text, with leading zeros restored and missing values set to `Unknown`.
4. Dates are parsed (an unparseable date becomes missing and is counted by the checks below), and `days_to_ship` is derived.
5. `sales`, `profit`, `quantity` and `discount` are forced to numbers; any value that cannot be parsed is reported.
6. Duplicate order lines are removed, comparing every column **except** `row_id`. Comparing whole rows would never find a duplicate, because `row_id` is unique. The notebooks display duplicates before removing them.

Checks (`validate_data`), each reported with a count:

| Check | What it looks for |
|---|---|
| missing cells | Empty cells anywhere in the table |
| duplicate lines | Repeated order lines, ignoring `row_id` |
| unparseable dates | Order or ship dates that could not be read |
| negative shipping days | Ship date earlier than order date |
| invalid discounts | Discount outside 0 to 1 |
| non-positive sales | Sales of zero or less |
| non-positive quantity | Quantity of zero or less |
| same-day shipments (information) | Ship date equal to order date; plausible, not an error |
| zero-profit lines (information) | Lines excluded from classification |
