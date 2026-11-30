# Data card

## FreshRetailNet-50K

- Source: https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K (v1.0)
- Paper: Wang et al., "FreshRetailNet-50K: A Stockout-Annotated Censored Demand Dataset
  for Latent Demand Recovery and Forecasting in Fresh Retail", arXiv:2505.16319
- License: CC BY 4.0
- Contents: 50,000 store-product series of perishable items from 898 stores in 18 cities,
  90 days of training data and a 7-day evaluation split, with hourly sales and hourly
  stock status
- Files and published SHA-256:
  - `train.parquet` `6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d`
  - `eval.parquet` `1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e`

The data is not redistributed in this repository. `make data` downloads it and checks
the hashes; `uz.data.load_daily` refuses a file named like an official split whose hash
differs.

## What this project uses

The seven id columns, `dt`, `sale_amount`, `stock_hour6_22_cnt`, `discount`,
`holiday_flag`, `activity_flag`, and the hourly columns `hours_sale` and
`hours_stock_status` (1 = out of stock). Weather columns are not used.

## Limits that shape every number reported here

- `sale_amount` is normalised by an undisclosed constant, so results are ratios, not
  kilograms or currency.
- Sales are censored by stockouts on 44% of store-product-days. Demand on those days is
  recovered from in-stock hours (`uz.recovery`) and is an estimate.
- Shelf life per product is not provided. The backtest assumes anything unsold at the end
  of the day is lost (one-day shelf life).
- Stores, products and categories are anonymised ids from one retailer in one country.
