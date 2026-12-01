# For judges: two minutes with UnsoldZero

Theme Track, Rethinking Waste. The waste: fresh food a store orders and never sells.

## Where to look

1. The page: https://bugeon151.github.io/unsoldzero/ (or `make serve`). The order sheet
   at the top is for a real store the model was never shown. Change the share of demand
   to serve and watch both columns move.
2. "Same shelves, less left over" replays that store's evaluation week against the
   7-day rule at the same availability.
3. The table under "Measured" is filled from `results/*.json`, the raw outputs of the
   experiments.

## By judging criterion

Every number below comes from real store records: 898 stores, no synthetic data.

**Impact on the waste problem (35%).** Prevention sits at the top of the EPA Wasted Food
Scale, above donation, composting and recycling. UnsoldZero acts there: it changes what is
ordered. On the dataset's official evaluation week (331,843 store-product-days) it left
29.9% less unsold than the strongest baseline while serving 90% of demand, and 30.8% less
while serving 95%. Against the 7-day average a store can compute by hand: 38.1% and 42.5%.

**Technical execution (25%).** Stockout-aware demand recovery from hourly stock status,
checked by hiding real hours (off by under 1%, where recorded sales are off by 29%). A
global quantile model on scale-normalised features. A backtest that compares policies at
equal fill rate with a bootstrap over series. 40 tests; the browser code is run under Node
against the Python values.

**Feasibility (20%).** No hardware and no integration: a CSV of daily sales is enough. The
model uses no store or product ids, and on 179 stores it had never seen it kept the same
gain (29.0% and 30.2%). It runs in the browser, so sales data never leaves the store. A store can pick the share
of demand to serve directly, or enter price, cost and salvage value and let the
newsvendor ratio pick it.
The approach has field evidence: a WWF and Pacific Coast Food Waste Commitment study of AI
ordering in 1,300 grocery stores reported 14.8% less food waste per store.

**Presentation (20%).** One page, real data, every number traceable to a result file.

## Reproduce

```bash
make setup && make test          # 40 tests on synthetic data
make data                        # downloads the dataset, checks SHA-256
make eval holdout new-store      # the three result files, 25 to 40 minutes each
```

## What this does not show

- A field trial. These are replays of recorded demand with different orders.
- Kilograms. The dataset's sales are normalised, so results are shares.
- Certainty about sold-out days. Their demand is estimated; 5.9% of days could not be
  estimated and are left out.
- Other retailers. One company, one country, two held-out windows.

## Sources

- UNEP Food Waste Index Report 2024: https://www.unep.org/news-and-stories/press-release/world-squanders-over-1-billion-meals-day-un-report
- EPA Wasted Food Scale: https://www.epa.gov/sustainable-management-food/wasted-food-scale
- PCFWC case study, AI ordering in grocery retail: https://pacificcoastcollaborative.org/wp-content/uploads/2022/12/PCFWC-Case-Study_AI_Final.pdf
- FreshRetailNet-50K: https://arxiv.org/abs/2505.16319
- Huber et al., "A data-driven newsvendor problem", EJOR 2019: https://doi.org/10.1016/j.ejor.2019.04.043
