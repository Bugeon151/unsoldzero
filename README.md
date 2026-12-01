# UnsoldZero

Order recommendations for perishable food that aim at one number: how much less goes
unsold at the same on-shelf availability.

A store uploads its sales history; UnsoldZero returns tomorrow's order quantity per
product. It learns from days where demand was fully visible, accounts for days where a
stockout hid part of it, and is judged against the rules stores already use.

Built for Arbiter Hacks V1, Theme Track: Rethinking Waste.

- Live page: https://bugeon151.github.io/unsoldzero/
- Demo video (2:43): https://youtu.be/di5Cv2seHRc
- Devpost: https://devpost.com/software/unsoldzero
- Every number quoted in this README, JUDGES.md and SUBMISSION.md is checked against the
  result files by `tests/test_docs.py`; the test fails if one drifts.

## Results

Unsold volume removed at the same fill rate (share of demand served), with 95% bootstrap
intervals over series. The model is fitted on all 50,000 series before each window.

| held-out window | store-product-days scored | vs strongest of 12 baselines, 90% / 95% fill | vs 7-day average of recorded sales, 90% / 95% fill |
|---|---|---|---|
| Official evaluation split, 26 Jun - 2 Jul 2024 | 331,843 | 29.9% (29.4-30.4) / 30.8% (30.2-31.3) | 38.1% (37.5-38.9) / 42.5% (41.9-43.2) |
| Last 14 days of the training split, 12-25 Jun 2024 | 666,888 | 26.6% (26.2-27.1) / 25.6% (25.1-26.2) | 35.8% (35.2-36.3) / 39.3% (38.6-40.0) |

The strongest baseline in all three settings is `ma7_safety_recovered`: a mean-plus-
safety-stock rule fed with the same recovered demand the model uses. The 7-day average of
recorded sales is the plainest rule a store can run from its own sales sheet, and the best
of the four sheet rules in 5 of the 6 comparisons (three settings, two fill rates). At 95%
fill in the 14-day window the promotion-aware average was stronger; the model left 38.4%
less unsold than it.

Promotion-aware baselines. The model is told the order day's planned discount, so four
rules that are told it too are among the twelve: the average of the recent days priced
like the order day, with and without safety stock, on recorded sales and on recovered
demand. None of them was the strongest baseline in the three headline settings; in the
shelf-life replays below one of them was the strongest in 1 of 12 cells. Against the best
of the four, the model left 32.0% / 31.9% less unsold on the official split at 90% / 95%
fill.

Days where nothing is estimated. On the 206,562 store-product-days of the official split
without a stockout, demand is fully recorded. There the model left 24.2% / 21.9% less
unsold than the strongest baseline (`ma7_safety`). These days are a selected sample, the
ones where demand stayed below stock, so this is a cross-check on the headline, not a
replacement for it.

What stock status adds. The official run was repeated with stock status taken away from
the model: fitted on recorded sales, without the stockout features (`make ablation`). At
90% / 95% fill the full model left 11.9% / 17.8% less unsold than this blind twin. Output:
[results/ablation_blind.json](results/ablation_blind.json).

Stores the model has never seen. 179 of the 898 stores were kept out of fitting entirely
and the model was given no store, product or category ids, only each product's own recent
history, promotion and calendar. On those stores, over the official evaluation days
(68,266 store-product-days): 29.0% (27.9-30.2) / 30.2% (28.9-31.4) less unsold than the
strongest baseline at 90% / 95% fill, and 37.2% / 42.0% less than the 7-day average.
Output: [results/new_store.json](results/new_store.json).

Shelf life. The dataset has no shelf life per product, so the same orders were replayed as
order-up-to levels with stock lasting 1, 2 or 3 days (oldest sold first, leftovers at the
end of the window counted as unsold). Reduction against the strongest baseline at 90% /
95% fill:

| shelf life | official split (38,988 series) | 14-day window (33,358 series) |
|---|---|---|
| 1 day | 29.9% / 31.4% | 25.4% / 27.7% |
| 2 days | 36.6% / 40.6% | 35.5% / 34.2% |
| 3 days | 35.9% / 41.6% | 42.0% / 42.0% |

Full outputs: [results/eval_official.json](results/eval_official.json) and
[results/holdout14_full.json](results/holdout14_full.json). These are counterfactual
numbers on real demand records, not a field trial; see the limits below.

Judges: [JUDGES.md](JUDGES.md) is a two-minute guide. The Devpost text is in
[SUBMISSION.md](SUBMISSION.md) and the video script in [video/script.md](video/script.md).

## Web app

![Order sheet for a store the model never saw](media/order-sheet.jpg)

`docs/` is a static site with no server and no build step. It shows the order sheet for
two stores the model never saw, replays their evaluation week against the 7-day rule and a
promotion-aware rule at the same availability, plays back a sold-out day hour by hour,
lets costs (price, cost, salvage value) set the share of demand to serve, downloads the
order sheet as a CSV, and runs the same model on a CSV you upload. The model is evaluated
in the browser by `docs/uz.js`; `tests/test_web.py` runs that code under Node and checks
it against Python.

```bash
make serve      # http://localhost:8000
make web        # refit the id-free model and rewrite docs/data, about 20 minutes
```

To publish it, enable GitHub Pages for the `main` branch, `/docs` folder.

## How it is measured

- Data: FreshRetailNet-50K (CC BY 4.0), 50,000 store-product series of perishables with
  hourly sales and hourly stock status. See [DATA_CARD.md](DATA_CARD.md).
- Demand recovery: 44% of store-product-days have a stockout, so recorded sales understate
  demand. Each series gets an intraday demand profile from its stockout-free days in the
  fitting period; on a stockout day, sales made while in stock are divided by the share of
  the profile those hours cover. Check: hiding hours of held-out stockout-free days with
  real stockout patterns, recorded sales fall 29% to 30% short of the truth; recovered
  demand is within 1% (+0.8% on the official split, -0.1% on the 14-day window).
- Decision: every day, each policy picks an order using only information from earlier days
  plus that day's planned promotion and calendar.
- Outcome: `unsold = max(order - demand, 0)`, `lost = max(demand - order, 0)`.
- Comparison: each policy is swept along one parameter to trace fill rate against unsold
  volume. Policies are compared by unsold volume at the same fill rate.
- Baselines: same weekday last week, 7-day average, four-week same-weekday average, a
  mean-plus-safety-stock rule, and two promotion-aware rules (the average of the last 28
  days priced like the order day, alone and with safety stock). Each of the six runs on
  recorded sales and again on recovered demand: twelve baselines.
- Pilot: a field pilot that splits each store's fresh products into two random halves
  needs 8 stores for one week to confirm the gain over the 7-day rule with 80% power, and
  12 stores against the strongest rule, simulated on the official week's records. Design,
  decision rule and log template: [PILOT.md](PILOT.md).

## Limits

- Scoring uses recovered demand as the truth on stockout days. It is an estimate; 5.9% of
  days cannot be recovered and are left out.
- Unsold volume is counted under a one-day shelf life because the dataset has no shelf
  life per product.
- Sales are normalised by an undisclosed constant, so results are ratios, not kilograms.
- One retailer, one country, two held-out windows of 7 and 14 days.
- `results/gate.json` is the first pass on the 14-day window with the model fitted on
  15,000 series. `results/gate_observed_only.json` is an earlier run scored only on
  stockout-free days; that choice conditions on the outcome. Both are kept for the record.
- Files ending in `_v1` are the three main runs before the promotion-aware baselines were
  added. The model's own numbers in them are identical to the current files.

## Run

```bash
make setup      # install
make test       # unit tests on synthetic data
make data       # download the dataset and check hashes
make eval       # official evaluation split -> results/eval_official.json
make holdout    # last 14 days of the training split -> results/holdout14_full.json
make new-store  # 20% of stores unseen, id-free model -> results/new_store.json
make ablation   # official split, model without stock status -> results/ablation_blind.json
```

Each full run takes 20 minutes to about an hour on two CPU cores and needs about 5 GB of RAM.

## License

Apache-2.0. Dataset: FreshRetailNet-50K, CC BY 4.0, Dingdong-Inc. Video narration: Piper with
the LibriTTS voice, CC BY 4.0.
