# Findings and Recommendations

Results from running the full analysis on the Superstore data: 9,993 order lines, 5,009 orders, January 2014 to December 2017. Every figure below comes from the notebooks' generated findings, so re-running them updates the evidence. Definitions are in [business_requirements.md](business_requirements.md).

## Summary

1. **The business is profitable but a small set of deep discounts destroys a large share of the profit.** Sales are $2.30M and profit $286K, a 12.5% margin. Lines discounted 30% or more are 13.9% of all lines but account for 88.7% of all losses.
2. **Discounting is the main driver of losses, and it survives controls.** After controlling for sub-category, region, segment and ship mode, margin falls by about 20 percentage points for every 10 points of extra discount.
3. **Furniture is the weak category** (2.5% margin against 12.5% overall), driven by Tables and Bookcases, which lose money overall, plus Supplies.
4. **Region, segment and ship mode matter much less than they appear.** Their differences are either not distinguishable from chance or negligible in size.
5. **Seasonality is strong and dependable.** November is the peak month and February the weakest.
6. **Loss-making lines can be flagged before they ship**, and tested on a later year the models meet the targets.

## Discounts

- Total profit is positive at discount levels of 0%, 10%, 15% and 20%, and negative at 30% and at every higher level.
- Margin is 21.8% on lines below 30% discount and **-37.3%** on lines at or above it.
- Discount and profit have a large negative rank correlation (Spearman -0.54, 95% interval -0.56 to -0.53).
- The raw relationship is -19.5 points of margin per +10 points of discount; with controls it is -20.0 (95% interval -20.5 to -19.6). Controls barely change it, so this is **not** a product-mix artefact.
- Losses are concentrated: 28 of 622 products with high-discount losses account for half of those losses. Binders have the largest high-discount loss (-38,510).
- A single company-wide discount policy is supported: segments do not respond to discounts differently once product mix is controlled (joint test p = 0.219).

**Recommendation:** put an approval step on discounts of 30% and above, and audit discount practice in Binders, Tables and Machines.

## Products and categories

- Technology earns the most profit ($145,455, 17.4% margin). Furniture has the lowest margin, and its interval (0.7% to 4.0%) lies entirely below the company margin.
- Supplies, Bookcases and Tables have negative total profit. Bookcases and Tables are profitable on lines below the 30% threshold, so discounting is a likely contributor; Supplies loses money even at low discounts.
- 127 of 1,106 assessed products are consistently loss-making, with a combined loss of $34,080. The list is exported to `outputs/consistently_loss_making_products.csv`.
- 20 of 301 loss-making products account for half of product-level losses.
- Chairs have the largest sales among sub-categories below the company margin ($328,168 at 8.1%).

**Recommendation:** work through the loss-making product list from the largest loss down, and review pricing in Tables, Bookcases and Supplies. The promote and review lists (277 and 234 products) rest on cut-offs that product managers should confirm.

## Regions

- West has the highest margin (14.9%) and Central the lowest (7.9%).
- Central's share of sales (21.8%) is well above its share of profit (13.9%).
- Central's gap comes from earning less **within** categories (-4.2 points), not from its product mix (-0.4 points).
- The region differences are statistically detectable but small (epsilon-squared 0.023), and no region's interval lies entirely below the company margin.

**Recommendation:** treat Central as a watch item, not an intervention case. Start with Furnishings within Furniture there (profit -$3,906, average discount 40.4%).

## Customers

- Segment differences in profit are not statistically supported (p = 0.107, negligible effect). Consumer gives the most total profit simply because it is the biggest segment.
- Behavioural clusters add information the Segment field does not (they are nearly independent of it). Three stable clusters emerge:

| Cluster | Customers | Share of profit |
|---|---|---|
| Core | 56% | 112% |
| Low-value | 26% | 12% |
| Loss-making | 17% | -25% |

**Recommendation:** do not prioritise by the Segment field. Review the discounts and products bought by the loss-making cluster, and test any campaign on a sample before rolling it out.

## Shipping

- Ship mode explains delivery time strongly, but not profit. No mode is clearly below the company margin, and expedited modes show no clear margin penalty (13.0% against 12.1% for Standard Class; intervals overlap).
- Days to ship and profit are essentially unrelated (Spearman -0.013).

**Recommendation:** there is no profit case for restricting a ship mode. The dataset has no shipping cost, so this says nothing about cost.

## Trends and seasonality

- Sales grew from $484K in 2014 to $733K in 2017 (14.9% a year compound). Profit rose from $49.6K to $93.4K, and margin from 10.2% to 12.7%.
- The underlying trend, with seasonality held fixed, is +21.6% a year for sales (interval +15.3% to +28.3%). The margin trend is **not** distinguishable from zero (+0.5 points a year, interval -0.9 to +2.0).
- Seasonality is dependable: November is strongest (sales index 185) and February weakest (30); each year's pattern correlates about 0.80 with the others.
- Profit rose by $43,883 from 2014 to 2017. Most came from growth in sales, but lines at 30% discount or more lost $19.5K more, and their margin worsened from -26.9% to -44.3%.
- The growth was broad: Technology (+$29.2K) and the West (+$23.7K) gained the most. Furniture (-$2.5K) and the South (-$3.0K) are the only category and region that fell. No customer segment fell.

**Recommendation:** plan stock, staffing and promotions around the November peak, and watch the deep-discount lines, which are the one place where performance is deteriorating.

## Models

All models were trained on 2014–2016 and tested on 2017. Nothing was chosen on the test year.

| Model | Result on the 2017 test year |
|---|---|
| Margin, features known at order time (gradient boosting) | R² 0.962 against a target of 0.30 |
| Margin, with history features including prior profit | R² 0.991 (notebook 11) |
| Loss classifier, order-time features | Recall 0.80 (0.76 to 0.83), precision 0.91 (0.88 to 0.93) |
| Loss classifier, with history features | Recall 0.971, precision 0.984 (notebook 11) |
| Simple rule (discount at or above 30%) | F1 0.83, against 0.85 for the model |

- **Discount is the model's main signal**, then sub-category and list price.
- **The model barely beats the simple rule.** A 30% discount cap already catches most losses, so the model's added value is modest. Its main use is a review queue, flagging risky lines before they ship.
- **Profit history adds a lot** (error falls by about 50%), but it is only available for products and customers seen before. The leakage tests show it uses strictly earlier orders only.

**Recommendation:** adopt the amended wording of R-ML-06 ("features may use profit only from orders dated strictly before the order being predicted") and keep the leakage tests as the control.

## Limitations

- The data has **no cost or shipping-cost information**, so it shows where profit is low but not why.
- It covers four years for one fictional company. Findings describe the past and are not forecasts.
- Results are **associations**. Controlling for sub-category, region, segment and ship mode compares like with like on those variables only.
- The R² values are high because margin in this dataset is largely set by discount and sub-category. Validate on a later period, and with real cost data, before relying on a model in practice.
- Several differences are statistically significant but tiny (region, ship mode). They are detectable because the sample is large, and they are not worth acting on.
- Thresholds and cut-offs (30%, minimum group sizes, promote and review margins) are working values awaiting business confirmation.