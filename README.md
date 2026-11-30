# UnsoldZero

Order recommendations for perishable food that aim at one number: how much less goes
unsold at the same on-shelf availability.

A store uploads its sales history; UnsoldZero returns tomorrow's order quantity per
product. It learns from days where demand was fully visible, accounts for days where a
stockout hid part of it, and is judged against the rules stores already use.

Built for Arbiter Hacks V1, Theme Track: Rethinking Waste.

## Result so far

Held-out days: the last 14 days of the training split (12-25 June 2024), 666,888
store-product-days. The model was fitted on 15,000 of the 50,000 series.

Unsold volume removed at the same fill rate, with 95% bootstrap intervals over series:

| compared with | 90% fill | 95% fill |
|---|---|---|
| 7-day average of recorded sales (strongest store heuristic) | 34.5% (34.0 to 35.0) | 36.6% (35.9 to 37.2) |
| mean + safety stock on recovered demand (strongest baseline overall) | 25.2% (24.8 to 25.7) | 22.3% (21.7 to 22.9) |

Full output: [results/gate.json](results/gate.json). These are counterfactual numbers on
real demand records, not a field trial; see the limits below.

## How it is measured

- Data: FreshRetailNet-50K (CC BY 4.0), 50,000 store-product series of perishables with
  hourly sales and hourly stock status. See [DATA_CARD.md](DATA_CARD.md).
- Demand recovery: 44% of store-product-days have a stockout, so recorded sales
  understate demand. Each series gets an intraday demand profile from its stockout-free
  days in the fitting period; on a stockout day, sales made while in stock are divided by
  the share of the profile those hours cover. Check: hiding hours of 395,394 held-out
  stockout-free days with real stockout patterns, recorded sales fall 29.9% short of the
  truth and recovered demand 0.1% short.
- Decision: every day, each policy picks an order using only information from earlier
  days plus that day's planned promotion and calendar.
- Outcome: `unsold = max(order - demand, 0)`, `lost = max(demand - order, 0)`.
- Comparison: each policy is swept along one parameter to trace fill rate against unsold
  volume. Policies are compared by unsold volume at the same fill rate.
- Baselines: same weekday last week, 7-day average, four-week same-weekday average and a
  mean-plus-safety-stock rule, each run on recorded sales and again on recovered demand.

## Limits

- Scoring uses recovered demand as the truth on stockout days. It is an estimate; 5.9% of
  days cannot be recovered and are left out.
- Unsold volume is counted under a one-day shelf life because the dataset has no shelf
  life per product.
- Sales are normalised by an undisclosed constant, so results are ratios, not kilograms.
- One retailer, one country, 14 held-out days.
- `results/gate_observed_only.json` is an earlier run scored only on stockout-free days.
  That choice conditions on the outcome and is kept for the record, not as a result.

## Run

```bash
make setup      # install
make test       # unit tests on synthetic data
make data       # download the dataset and check hashes
make gate       # run the experiment, write results/gate.json
```

## License

Apache-2.0. Dataset: CC BY 4.0, Dingdong-Inc.
