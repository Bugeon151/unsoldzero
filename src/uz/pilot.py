"""How many stores a field pilot needs, simulated on real held-out demand.

Pilot design: in each pilot store the products are split at random into two halves for
one week. One half is ordered by UnsoldZero, the other by the store's current rule, and
both are held to the same availability. The outcome per store is

    unsold per unit of demand in the UnsoldZero half
    - unsold per unit of demand in the rule half

and the pilot succeeds when a two-sided one-sample t-test on these store values rejects
"no difference" at the 5% level with the mean below zero. A difference, not a log ratio,
so a half that leaves nothing unsold needs no special treatment. Only stores with at least
MIN_PRODUCTS products that had demand in the week take part, as in a real pilot store.

`series_week` turns one experiment run into per-series sums at a single matched fill rate;
`simulate` replays the pilot many times on those sums to estimate its power.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from uz.data import KEYS

FILL = 0.90  # the availability both halves are held to
COMPARATORS = ("ma7", "ma7_safety_recovered")  # store practice, and the strongest rule
STORES = (2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30)
ALPHA = 0.05
MIN_PRODUCTS = 10  # products with demand in the week, for a store to take part


def fill(q: np.ndarray, d: np.ndarray) -> float:
    return float(1.0 - np.maximum(d - q, 0.0).sum() / d.sum())


def match(rule: Callable, cols: dict, d: np.ndarray, target: float, grid: np.ndarray):
    """The parameter at which `rule` reaches fill `target` exactly, found by bisection over
    the rule's own grid range (every rule's orders grow with its parameter)."""
    lo, hi = float(grid.min()), float(grid.max())
    if not fill(rule(cols, lo), d) <= target <= fill(rule(cols, hi), d):
        raise ValueError(f"fill {target:.3f} is outside the rule's range")
    for _ in range(60):
        mid = (lo + hi) / 2
        if fill(rule(cols, mid), d) < target:
            lo = mid
        else:
            hi = mid
    p = (lo + hi) / 2
    return p, rule(cols, p)


def series_week(
    keys: pl.DataFrame,
    d: np.ndarray,
    model_orders: list[np.ndarray],
    quantiles: tuple[float, ...],
    cols: dict,
    rules: dict,
) -> tuple[pl.DataFrame, dict]:
    """Per-series sums over the held-out window, every policy at one matched fill rate.

    UnsoldZero uses the quantile level whose fill is closest to FILL; each comparator is
    then solved to that exact fill, so all policies serve the same share of demand."""
    fills = [fill(q, d) for q in model_orders]
    i = int(np.argmin([abs(f - FILL) for f in fills]))
    target = fills[i]
    cols_out = {"demand": d, "uz_order": model_orders[i]}
    params = {}
    for c in COMPARATORS:
        grid, rule = rules[c]
        params[c], cols_out[f"{c}_order"] = match(rule, cols, d, target, grid)
    frame = keys.with_columns(
        demand=pl.Series(d),
        uz_unsold=pl.Series(np.maximum(model_orders[i] - d, 0.0)),
        uz_lost=pl.Series(np.maximum(d - model_orders[i], 0.0)),
        **{
            f"{c}_{kind}": pl.Series(
                np.maximum(cols_out[f"{c}_order"] - d, 0.0)
                if kind == "unsold"
                else np.maximum(d - cols_out[f"{c}_order"], 0.0)
            )
            for c in COMPARATORS
            for kind in ("unsold", "lost")
        },
    )
    sums = frame.group_by(KEYS).agg(pl.all().sum()).sort(KEYS)
    meta = {"quantile": quantiles[i], "fill": target, "params": params}
    return sums, meta


def _stores(series: pl.DataFrame, comparator: str) -> list[tuple[np.ndarray, ...]]:
    out = []
    for _, g in series.filter(pl.col("demand") > 0).group_by("store_id", maintain_order=True):
        if g.height < MIN_PRODUCTS:
            continue
        out.append(
            tuple(
                g[c].to_numpy().astype(np.float64)
                for c in ("demand", "uz_unsold", f"{comparator}_unsold", "uz_lost",
                          f"{comparator}_lost")
            )
        )  # fmt: skip
    return out


def _store_value(store, rng) -> tuple[float, float]:
    """One random split of one store: (UnsoldZero half's unsold rate, rule half's unsold
    rate, fill gap UZ - rule). Every product in the pool had demand, so both halves do."""
    d, uz_u, rule_u, uz_l, rule_l = store
    order = rng.permutation(d.size)
    a, b = order[: d.size // 2], order[d.size // 2 :]
    ra = uz_u[a].sum() / d[a].sum()
    rb = rule_u[b].sum() / d[b].sum()
    gap = (1 - uz_l[a].sum() / d[a].sum()) - (1 - rule_l[b].sum() / d[b].sum())
    return float(ra), float(rb), float(gap)


def simulate(
    series: pl.DataFrame,
    comparator: str = "ma7",
    stores: tuple[int, ...] = STORES,
    reps: int = 2000,
    seed: int = 0,
) -> dict:
    """Power of the pilot for each number of stores, one week each."""
    pool = _stores(series, comparator)
    rng = np.random.default_rng(seed)
    rows = []
    for n in stores:
        if n > len(pool):
            break
        hits, effects, gaps = 0, [], []
        for _ in range(reps):
            pick = rng.choice(len(pool), size=n, replace=False)
            vals = np.array([_store_value(pool[j], rng) for j in pick])
            x = vals[:, 0] - vals[:, 1]
            gaps.extend(vals[:, 2])
            t = stats.ttest_1samp(x, 0.0)
            hits += bool(t.pvalue < ALPHA and x.mean() < 0)
            effects.append(1 - vals[:, 0].mean() / vals[:, 1].mean())
        rows.append(
            {
                "stores": n,
                "power": hits / reps,
                "median_reduction": float(np.median(effects)),
                "reduction_p10_p90": [float(v) for v in np.percentile(effects, [10, 90])],
                "median_fill_gap": float(np.median(gaps)),
            }
        )
    return {"comparator": comparator, "reps": reps, "pool_stores": len(pool), "rows": rows}


def needed(rows: list[dict], power: float = 0.8) -> int | None:
    """Smallest number of stores whose simulated power reaches `power`."""
    return next((r["stores"] for r in rows if r["power"] >= power), None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--series", default="results/series_week.parquet")
    ap.add_argument("--meta", default="results/eval_official.json")
    ap.add_argument("--out", default="results/pilot.json")
    ap.add_argument("--reps", type=int, default=2000)
    a = ap.parse_args()
    series = pl.read_parquet(a.series)
    run = json.loads(Path(a.meta).read_text())
    out = {
        "design": "per store, a random half of products on UnsoldZero and the rest on the rule, "
        "for one week",
        "alpha": ALPHA,
        "matched": run["series_week"],
        "series": series.height,
        "stores_available": series["store_id"].n_unique(),
        "by_comparator": {},
    }
    for c in COMPARATORS:
        sim = simulate(series, c, reps=a.reps)
        sim["stores_for_80_power"] = needed(sim["rows"])
        out["by_comparator"][c] = sim
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
