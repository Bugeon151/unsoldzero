# Devpost submission text

Track: Theme Track, Rethinking Waste.

## Name and tagline

UnsoldZero

Tomorrow's order for every fresh product: 29.9% less food left unsold at the same
availability, measured on 331,843 real store-product-days from 898 stores. No synthetic data.

## Theme Track paragraph: the waste problem and how success is measured

The waste I targeted is fresh food that a store orders but does not sell. The world wasted
1.05 billion tonnes of food in 2022, 131 million tonnes of it in retail (UNEP Food Waste
Index 2024), and preventing waste ranks above every way of treating it (EPA Wasted Food
Scale). Stores over-order because they plan from recorded sales, and sales are wrong on
exactly the days that matter: in the data I used, 44% of store-product-days had a
stockout, so the till stopped counting while people kept coming. I measure success by one
number: units left unsold while serving the same share of demand. On the dataset's
official evaluation week UnsoldZero left 29.9% less unsold than the strongest of twelve
baselines at 90% of demand served and 30.8% less at 95%; on 179 stores it had never seen,
29.0% and 30.2%. In a store, the same measure applies: units discarded per unit sold, at
equal on-shelf availability. A field pilot that splits each store's fresh products into
two random halves needs 8 stores for one week to confirm the gain over the 7-day rule with
80% power, and 12 stores against the strongest rule, simulated on the same records
(PILOT.md in the repository).

## What it does

A store uploads its daily sales (date, product, units sold, and optionally the hour a
product sold out). UnsoldZero returns tomorrow's order quantity for every product at the
availability the store chooses, or at the availability its own costs imply (price, cost
and what an unsold unit is still worth). It first estimates the demand hidden by stockouts, then
predicts a range of demand for tomorrow, then picks the order that serves the chosen share
of that demand. The page also replays past days so a store can see how much each way of
ordering would have left unsold, and the order sheet downloads as a CSV.

## How I built it

- Data: FreshRetailNet-50K (CC BY 4.0), 50,000 store-product histories of perishables
  from 898 stores with hourly sales and hourly stock status.
- Demand recovery: each product's intraday sales shape is learned from days without a
  stockout; on a stockout day, sales made while in stock are divided by the share of the
  day those hours cover. Hiding real hours to test it, the estimate was within 1% of the
  truth; recorded sales were 29% short.
- Model: LightGBM quantile regression on leak-free features (lags, trailing means,
  promotion, calendar, stockout history), normalised by each product's own scale so one
  model serves every product. The deployed variant uses no store or product ids.
- Evaluation: every policy orders from earlier days only; policies are compared by unsold
  volume at the same fill rate, with bootstrap intervals over series. Twelve baselines:
  store heuristics, safety-stock rules and promotion-aware rules that see the same planned
  discount the model sees, each on recorded sales and on recovered demand.
- Checks on the headline: on days with no stockout, where nothing is estimated, the model
  still left 24.2% less unsold (90% served) and 21.9% less (95%). Refitted without any stock
  status, the model left more unsold: the full model beats that blind twin by 11.9%.
- Every result comes from real store records. No synthetic data is used anywhere in the
  evaluation, and the two demo stores on the page were never shown to the model.
- Web app: static, no server. The trees are exported to JSON and evaluated in the browser;
  a test runs the browser code under Node against the Python values.

## Results

| held-out data | store-product-days | vs strongest of 12 baselines, 90% / 95% served | vs 7-day average, 90% / 95% |
|---|---|---|---|
| Official evaluation week, all stores | 331,843 | 29.9% / 30.8% | 38.1% / 42.5% |
| Earlier two-week window | 666,888 | 26.6% / 25.6% | 35.8% / 39.3% |
| 179 stores never seen, no ids | 68,266 | 29.0% / 30.2% | 37.2% / 42.0% |

With stock that lasts two or three days instead of one, the gap to the strongest baseline
at 90% served was 36.6% and 35.9%.

## Limits

These are replays of recorded demand, not a field trial. Demand on sold-out days is an
estimate. Sales in the dataset are normalised, so results are shares, not kilograms. The
data comes from one retailer in one country.

## What's next

- The pilot in PILOT.md: 8 stores for one week, half of each store's fresh products on
  UnsoldZero, discards weighed in both halves.
- Per-product shelf life and case-pack sizes in the order.
- Markdown timing: when a product is selling slower than forecast, suggest a discount
  before it becomes waste.

## Built with

python, lightgbm, polars, numpy, pyarrow, javascript, html, css, node, pytest, github-pages

## Links

- Code: https://github.com/Bugeon151/unsoldzero
- Live page: https://bugeon151.github.io/unsoldzero/
- Video: https://youtu.be/di5Cv2seHRc (narration is synthetic speech: Piper, LibriTTS voice, CC BY 4.0).
