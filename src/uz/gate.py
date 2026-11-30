"""Go/no-go experiment: does the quantile model cut unsold volume at equal fill rate?

Fits on all but the last `test_days` days of the training split, scores every policy on
the held-out days whose demand was fully observed (no stockout hour between 6:00 and
22:00), and writes the frontiers plus same-fill-rate reductions to JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from uz import backtest as bt
from uz.data import KEYS, load_daily
from uz.features import build
from uz.model import QUANTILES, fit, predict
from uz.policies import BASELINES, PRACTICE

TARGETS = (0.80, 0.85, 0.90, 0.95)
GATE_TARGETS = (0.90, 0.95)
THRESHOLD = 0.15


def run(
    train: str,
    fit_series: int = 15000,
    test_days: int = 14,
    rounds: int = 200,
    seed: int = 0,
    check_hash: bool = True,
    boot: int = 500,
    threads: int = 0,
) -> dict:
    t0 = time.time()
    raw = load_daily(train, check_hash=check_hash)
    feats, eps = build(raw)
    cut = int(feats["day"].max()) - test_days
    keys = feats.select(KEYS).unique(maintain_order=True)
    pick = keys.sample(n=min(fit_series, keys.height), seed=seed)
    fit_df = feats.filter(pl.col("day") <= cut).join(pick, on=KEYS, how="semi")
    held = feats.filter(pl.col("day") > cut)
    test = held.filter(pl.col("observed")).join(
        keys.with_row_index("sid"), on=KEYS, how="left", maintain_order="left"
    )
    d = test["sale_amount"].to_numpy().astype(np.float64)
    sid, n = test["sid"].to_numpy().astype(np.int64), keys.height

    cols = {c: test[c].to_numpy().astype(np.float64) for c in ("lag7", "mean7", "dow4", "std14")}
    sums = {
        name: bt.sweep(name, grid, (rule(cols, p) for p in grid), d, sid, n)
        for name, (grid, rule) in BASELINES.items()
    }
    orders = [predict(fit(fit_df, a, rounds, threads), test) for a in QUANTILES]
    model = sums["unsoldzero"] = bt.sweep("unsoldzero", QUANTILES, orders, d, sid, n)

    def at(s: bt.Sums, target: float) -> float:
        return bt.unsold_at(*s.curve(), target)

    compare = {}
    for name in BASELINES:
        rows = []
        for t in TARGETS:
            lo, hi = bt.bootstrap(model, sums[name], t, boot, seed)
            rows.append(
                {
                    "fill": t,
                    "baseline_unsold": at(sums[name], t),
                    "model_unsold": at(model, t),
                    "reduction": bt.reduction(model, sums[name], t),
                    "ci95": [lo, hi],
                }
            )
        compare[name] = rows

    gate = {}
    for t in GATE_TARGETS:
        reach = [b for b in PRACTICE if np.isfinite(at(sums[b], t))]
        best = min(reach, key=lambda b: at(sums[b], t)) if reach else None
        gate[str(t)] = {
            "strongest_practice": best,
            "reduction": bt.reduction(model, sums[best], t) if best else float("nan"),
        }
    reds = [g["reduction"] for g in gate.values()]
    worst = min(reds) if all(np.isfinite(reds)) else float("nan")

    def wape(q: np.ndarray) -> float:
        return float(np.abs(q - d).sum() / d.sum())

    return {
        "data": {
            "rows": raw.height,
            "series": n,
            "first_day": str(raw["dt"].min()),
            "last_day": str(raw["dt"].max()),
            "held_out_days": test_days,
            "held_out_rows": held.height,
            "scored_rows": test.height,
            "scored_share_of_rows": test.height / held.height,
            "scored_share_of_recorded_sales": float(d.sum() / held["sale_amount"].sum()),
            "fit_rows_observed": fit_df.filter(pl.col("observed")).height,
            "fit_series": pick.height,
            "scale_eps": eps,
        },
        "frontiers": {
            k: {
                "params": s.params.tolist(),
                "fill": s.curve()[0].tolist(),
                "unsold": s.curve()[1].tolist(),
            }
            for k, s in sums.items()
        },
        "wape": {
            "unsoldzero_q50": wape(orders[QUANTILES.index(0.5)]),
            **{
                b: wape(cols[c])
                for b, c in (("last_week", "lag7"), ("ma7", "mean7"), ("dow4", "dow4"))
            },
        },
        "compare": compare,
        "gate": {
            "threshold": THRESHOLD,
            "targets": gate,
            "min_reduction": worst,
            "passed": bool(worst >= THRESHOLD),
        },
        "config": {
            "fit_series": fit_series,
            "test_days": test_days,
            "rounds": rounds,
            "seed": seed,
            "bootstrap": boot,
            "quantiles": list(QUANTILES),
        },
        "seconds": round(time.time() - t0, 1),
    }


def clean(x):
    """Replace non-finite floats with None so the result is strict JSON."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def report(res: dict) -> str:
    lines = [
        "| baseline | fill | baseline unsold | model unsold | reduction | 95% CI |",
        "|---|---|---|---|---|---|",
    ]

    def pct(v) -> str:
        return "n/a" if v is None else f"{v:.1%}"

    def num(v) -> str:
        return "n/a" if v is None else f"{v:.4f}"

    for name, rows in res["compare"].items():
        for r in rows:
            lines.append(
                f"| {name} | {r['fill']:.0%} | {num(r['baseline_unsold'])} | "
                f"{num(r['model_unsold'])} | {pct(r['reduction'])} | "
                f"{pct(r['ci95'][0])} to {pct(r['ci95'][1])} |"
            )
    g = res["gate"]
    lines.append(
        f"\ngate: min reduction {pct(g['min_reduction'])} vs strongest practice rule "
        f"(threshold {g['threshold']:.0%}) -> {'PASS' if g['passed'] else 'FAIL'}"
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="results/gate.json")
    ap.add_argument("--fit-series", type=int, default=15000)
    ap.add_argument("--test-days", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--no-hash", action="store_true")
    a = ap.parse_args()
    res = clean(
        run(a.train, a.fit_series, a.test_days, a.rounds, a.seed, not a.no_hash, threads=a.threads)
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(report(res))


if __name__ == "__main__":
    main()
