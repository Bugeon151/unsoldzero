# UnsoldZero

Order recommendations for perishable food that aim at one number: how much less goes
unsold at the same on-shelf availability.

A store uploads its sales history; UnsoldZero returns tomorrow's order quantity per
product. It learns from days where demand was fully visible, accounts for days where a
stockout hid part of it, and is judged against the rules stores already use.

Built for Arbiter Hacks V1, Theme Track: Rethinking Waste.

## Status

Evaluation harness and first model are in place. The go/no-go experiment on
FreshRetailNet-50K has not been run yet; no result is claimed here until
`results/gate.json` exists.

## How it is measured

- Data: FreshRetailNet-50K (CC BY 4.0), 50,000 store-product series of perishables with
  hourly stock status. See [DATA_CARD.md](DATA_CARD.md).
- Decision: every day, each policy picks an order using only information from earlier
  days plus that day's planned promotion and calendar.
- Scoring days: held-out days with no stockout hour between 6:00 and 22:00, so recorded
  sales equal demand.
- Outcome: `unsold = max(order - demand, 0)`, `lost = max(demand - order, 0)`.
- Comparison: each policy is swept along one parameter to trace fill rate against unsold
  volume. Policies are compared by unsold volume at the same fill rate, with a bootstrap
  over series.
- Baselines: same weekday last week, 7-day average, four-week same-weekday average, and
  a textbook mean-plus-safety-stock rule.

## Run

```bash
make setup      # install
make test       # unit tests on synthetic data
make data       # download the dataset and check hashes
make gate       # run the experiment, write results/gate.json
```

## License

Apache-2.0. Dataset: CC BY 4.0, Dingdong-Inc.
