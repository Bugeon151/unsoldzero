# Pilot protocol: confirming the gain in a real store

The results in the README are replays of recorded demand, not a field trial. This is how a
retailer would check them on its own shelves, and how many stores that takes.

## Design

1. Take the fresh products a store orders every day.
2. Split them at random into two halves. One half is ordered with UnsoldZero, the other
   with the store's current method. Both halves aim at the same availability: on the page,
   pick the share of demand to serve that matches what the store achieves today.
3. Run for one week. Log every product every day in
   [`docs/pilot_log_template.csv`](docs/pilot_log_template.csv): what was ordered, sold,
   left at close and discarded, and the hour it sold out if it did.

## What is measured

- **Primary outcome:** units left unsold at close per unit sold, in each half.
- **Guardrail:** availability. Hours sold out per product; the UnsoldZero half must not
  sell out more often than the other half.
- **Decision rule, fixed before the pilot starts:** per store, the UnsoldZero half's
  unsold rate minus the other half's; across stores, a two-sided one-sample t-test at the
  5% level. The pilot confirms the gain if the test rejects and the mean difference is
  below zero.

## How many stores

The design was replayed 2,000 times per pilot size on the official evaluation week of
FreshRetailNet-50K. Stores with at least 10 products that had demand that week took part
(887 of 898). Every policy was held to the same availability, 88.8% of demand served, and
each store's products were split at random in every replay. Output:
[`results/pilot.json`](results/pilot.json), reproduced by `make pilot`.

| stores, one week each | power vs 7-day average | reduction a pilot measures (10th to 90th percentile) | power vs strongest rule | reduction a pilot measures (10th to 90th percentile) |
|---|---|---|---|---|
| 2 | 15.0% | 34% (11% to 50%) | 9.9% | 29% (1% to 48%) |
| 3 | 36.6% | 33% (14% to 46%) | 24.6% | 29% (7% to 44%) |
| 4 | 53.0% | 34% (17% to 45%) | 35.4% | 29% (10% to 43%) |
| 5 | 67.5% | 34% (19% to 44%) | 44.3% | 29% (13% to 41%) |
| 6 | 74.0% | 33% (20% to 43%) | 52.0% | 28% (15% to 40%) |
| 8 | 84.5% | 33% (22% to 42%) | 68.2% | 29% (17% to 39%) |
| 10 | 91.5% | 33% (24% to 41%) | 77.3% | 29% (18% to 38%) |
| 12 | 95.5% | 33% (24% to 40%) | 84.7% | 29% (18% to 37%) |
| 15 | 98.0% | 33% (25% to 39%) | 92.3% | 28% (20% to 36%) |
| 20 | 99.6% | 33% (26% to 39%) | 97.0% | 28% (21% to 35%) |
| 30 | 100.0% | 33% (27% to 37%) | 99.7% | 28% (22% to 34%) |

- Against the 7-day average, the rule a store can run from its sales sheet, **8 stores**
  for one week reach 80% power.
- Against the strongest rule in the experiments (mean plus safety stock on recovered
  demand), **12 stores** for one week reach 80% power.
- The availability guardrail held in the simulated pilots: the UnsoldZero half served
  slightly more of its demand than the other half, a median gap of 0.4 percentage points.

## Limits

- One week of one retailer's records. Store-weeks are treated as independent, so running
  the same stores for more weeks is not the same as adding stores.
- In the field the outcome is computed from sales; on sold-out days demand is not
  observed. The simulation scores against recovered demand.
- The two halves hold different products. A random split averages that out across stores,
  not within one store.
- Staff may override an order. Log it in the `notes` column and report how often it
  happened.
