"""Go/no-go experiment: does the quantile model cut unsold volume at equal fill rate?

1. Recover latent demand on stockout days from hourly sales and stock status, using
   intraday profiles learned on the fitting period only.
2. Fit quantile models on all but the last `test_days` days.
3. Score every policy on all held-out days with a demand value, not only on days
   without a stockout (which would condition on the outcome), and break the result
   down by how long the product was out of stock.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from uz import backtest as bt
from uz import pilot
from uz.data import HOURLY, KEYS, load
from uz.features import FEATURES, PORTABLE, RULE_COLUMNS, STOCK_FEATURES, build
from uz.model import QUANTILES, fit, predict
from uz.policies import BASELINES, PRACTICE, RECORDED
from uz.recovery import WINDOW, overall, profiles, recover

TARGETS = (0.80, 0.85, 0.90, 0.95)
GATE_TARGETS = (0.90, 0.95)
THRESHOLD = 0.15
SHELF_LIVES = (1, 2, 3)
BLIND_QUANTILES = (*QUANTILES, 0.99, 0.995)  # the blind model must order more to keep up
GROUPS = {"all": (0, 99), "no_stockout": (0, 0), "out_1_3h": (1, 3), "out_4h_plus": (4, 99)}


def censor_check(hs, out, prof_rows, clean_days: np.ndarray, donors: np.ndarray, seed: int) -> dict:
    """Hide hours of held-out stockout-free days using stock patterns copied from real
    stockout days, recover demand, and compare with the truth."""
    rng = np.random.default_rng(seed)
    pattern = out[rng.choice(donors, clean_days.size)].copy()
    hidden = hs[clean_days].copy()
    hidden[:, WINDOW][pattern[:, WINDOW] == 1] = 0.0
    truth = hs[clean_days].sum(1, dtype=np.float64)
    rec, _ = recover(hidden, pattern, prof_rows[clean_days])
    ok = np.isfinite(rec)
    return {
        "days": int(clean_days.size),
        "recoverable_share": float(ok.mean()),
        "recorded_bias": float(hidden[ok].sum() / truth[ok].sum() - 1),
        "recovered_bias": float(rec[ok].sum() / truth[ok].sum() - 1),
        "recovered_wape": float(np.abs(rec[ok] - truth[ok]).sum() / truth[ok].sum()),
    }


def prepare(paths: list[str], test_days: int, seed: int, check_hash: bool):
    """Load and recover demand. Returns (daily frame with `demand` and `sid`, cut day, info)."""
    raw = load(*paths, hourly=True, check_hash=check_hash).with_columns(
        sid=pl.struct(KEYS).rle_id().cast(pl.Int64),
        day=pl.int_range(1, pl.len() + 1, dtype=pl.Int32).over(KEYS),
    )
    hs, out = raw["hours_sale"].to_numpy(), raw["hours_stock_status"].to_numpy()
    sid, day = raw["sid"].to_numpy(), raw["day"].to_numpy()
    _, pid = np.unique(raw["product_id"].to_numpy(), return_inverse=True)
    n = int(sid.max()) + 1
    cut = int(day.max()) - test_days
    fit_days = day <= cut
    prof_rows = profiles(hs, out, fit_days, sid, pid, n, int(pid.max()) + 1)[sid]
    demand, _ = recover(hs, out, prof_rows)
    stockout = out[:, WINDOW].any(1)
    check = censor_check(
        hs, out, prof_rows, np.flatnonzero(~fit_days & ~stockout),
        np.flatnonzero(~fit_days & stockout), seed,
    )  # fmt: skip
    sold = raw["sale_amount"].to_numpy().astype(np.float64)
    ok = np.isfinite(demand)
    eps = 0.1 * float(sold[fit_days].mean())
    info = {
        "rows": raw.height,
        "series": n,
        "first_day": str(raw["dt"].min()),
        "last_day": str(raw["dt"].max()),
        "stockout_day_share": float(stockout.mean()),
        "unrecoverable_day_share": float(1 - ok.mean()),
        "recovered_over_recorded": float(demand[ok].sum() / sold[ok].sum()),
        "censor_check": check,
        "scale_eps": eps,
        "profile": overall(hs, out, fit_days).tolist(),
    }
    frame = raw.drop(*HOURLY, "day").with_columns(demand=pl.Series(demand).fill_nan(None))
    return frame, cut, info


def unseen_stores(df: pl.DataFrame, fraction: float, seed: int) -> pl.Series:
    """The stores kept out of fitting, chosen reproducibly."""
    return df["store_id"].unique().sort().sample(fraction=fraction, seed=seed)


def run(
    train: str | list[str],
    fit_series: int = 15000,
    test_days: int = 14,
    rounds: int = 200,
    seed: int = 0,
    check_hash: bool = True,
    boot: int = 500,
    threads: int = 0,
    holdout_stores: float = 0.0,
    portable: bool = False,
    blind: bool = False,
    series_out: str | None = None,
) -> dict:
    """`holdout_stores` keeps that share of stores out of fitting and scores only them;
    `portable` drops the id features so the model can serve stores it has never seen;
    `blind` is the ablation: the same model with stock status taken away (fitted on
    recorded sales, no stockout features), scored on the same days against the same demand.
    `series_out` also writes per-series sums with every policy at one matched fill rate, for
    the pilot simulation in `uz.pilot`."""
    t0 = time.time()
    paths = [train] if isinstance(train, str) else list(train)
    frame, cut, info = prepare(paths, test_days, seed, check_hash)
    frame = frame.with_columns(truth="demand")
    if blind:
        frame = frame.with_columns(demand=pl.col("sale_amount").cast(pl.Float64))
    rules = RECORDED if blind else BASELINES
    quantiles = BLIND_QUANTILES if blind else QUANTILES
    feats = build(frame, info["scale_eps"])
    n = info["series"]
    pick = feats.select(KEYS).unique(maintain_order=True)
    pick = pick.sample(n=min(fit_series, pick.height), seed=seed)
    fit_df = feats.filter(pl.col("day") <= cut).join(pick, on=KEYS, how="semi")
    held = feats.filter(pl.col("day") > cut)
    if holdout_stores:
        unseen = unseen_stores(feats, holdout_stores, seed).implode()
        fit_df = fit_df.filter(~pl.col("store_id").is_in(unseen))
        held = held.filter(pl.col("store_id").is_in(unseen))
    features = PORTABLE if portable else FEATURES
    if blind:
        features = [f for f in features if f not in STOCK_FEATURES]
    del frame, feats  # the full frames are large and no longer needed
    test = held.filter(pl.col("truth").is_not_null())
    d, sid = test["truth"].to_numpy().astype(np.float64), test["sid"].to_numpy()
    hours = test["stock_hour6_22_cnt"].to_numpy()
    cols = {c: test[c].to_numpy().astype(np.float64) for c in RULE_COLUMNS}
    grids = {**{k: g for k, (g, _) in rules.items()}, "unsoldzero": np.array(quantiles)}
    model_orders = [predict(fit(fit_df, a, rounds, threads, features), test) for a in quantiles]
    fit_info = {
        "fit_stores": fit_df["store_id"].n_unique(),
        "fit_series": fit_df.select(KEYS).n_unique(),
        "fit_rows": fit_df.filter(pl.col("demand").is_not_null()).height,
    }
    del fit_df
    series_meta = None
    if series_out:
        if blind:
            raise ValueError("series_out compares against recovered-demand rules; not with blind")
        sums, series_meta = pilot.series_week(
            test.select(KEYS), d, model_orders, quantiles, cols, rules
        )
        Path(series_out).parent.mkdir(parents=True, exist_ok=True)
        sums.write_parquet(series_out)

    def orders(k: str):
        """One order vector per swept parameter. Rule orders are recomputed on each pass:
        there are hundreds of them and keeping all would not fit in memory."""
        if k == "unsoldzero":
            return iter(model_orders)
        grid, rule = rules[k]
        return (rule(cols, p) for p in grid)

    def sums(mask: np.ndarray) -> dict[str, bt.Sums]:
        return {
            k: bt.sweep(k, grids[k], (q[mask] for q in orders(k)), d[mask], sid[mask], n)
            for k in grids
        }

    def at(s: bt.Sums, target: float) -> float:
        return bt.unsold_at(*s.curve(), target)

    groups, total = {}, {}
    for g, (lo, hi) in GROUPS.items():
        mask = (hours >= lo) & (hours <= hi)
        s = sums(mask)
        model, bases = s["unsoldzero"], {k: s[k] for k in rules}
        ci = bt.bootstrap(model, bases, TARGETS, boot, seed) if g == "all" else None
        compare = {}
        for k, b in bases.items():
            compare[k] = [
                {
                    "fill": t,
                    "baseline_unsold": at(b, t),
                    "model_unsold": at(model, t),
                    "reduction": bt.reduction(model, b, t),
                    **({"ci95": list(ci[k][t])} if ci else {}),
                }
                for t in TARGETS
            ]
        groups[g] = {
            "rows": int(mask.sum()),
            "demand_share": float(d[mask].sum() / d.sum()),
            "compare": compare,
        }
        if g == "all":
            total = s

    # multi-day shelf life, on series whose whole held-out window has a demand value
    whole = np.bincount(sid, minlength=n)[sid] == test_days
    grid_d = d[whole].reshape(-1, test_days)
    shelf = {"series": int(grid_d.shape[0]), "by_days": {}}
    for life in SHELF_LIVES:
        ss = {
            k: bt.shelf_sweep(
                k, grids[k], (q[whole].reshape(-1, test_days) for q in orders(k)), grid_d, life
            )
            for k in grids
        }
        rows = {}
        for t in GATE_TARGETS:
            reach = [b for b in rules if np.isfinite(at(ss[b], t))]
            best = min(reach, key=lambda b: at(ss[b], t)) if reach else None
            rows[str(t)] = {
                "model_unsold": at(ss["unsoldzero"], t),
                "strongest": best,
                "reduction_vs_strongest": (
                    bt.reduction(ss["unsoldzero"], ss[best], t) if best else float("nan")
                ),
                "reduction_vs_ma7": bt.reduction(ss["unsoldzero"], ss["ma7"], t),
            }
        shelf["by_days"][str(life)] = rows

    def strongest(names, t: float) -> str | None:
        reach = [b for b in names if np.isfinite(at(total[b], t))]
        return min(reach, key=lambda b: at(total[b], t)) if reach else None

    gate = {}
    for t in GATE_TARGETS:
        row = {}
        for label, names in (("any_baseline", tuple(rules)), ("store_practice", PRACTICE)):
            best = strongest(names, t)
            red = bt.reduction(total["unsoldzero"], total[best], t) if best else float("nan")
            row[label] = {"strongest": best, "reduction": red}
        gate[str(t)] = row
    reds = [row["any_baseline"]["reduction"] for row in gate.values()]
    worst = min(reds) if all(np.isfinite(reds)) else float("nan")

    def wape(q: np.ndarray) -> float:
        return float(np.abs(q - d).sum() / d.sum())

    point = {k: rules[k][1](cols, 1.0) for k in rules if "safety" not in k}
    point["unsoldzero_q50"] = model_orders[quantiles.index(0.5)]
    return {
        "data": {
            **info,
            "held_out_days": test_days,
            "held_out_first_day": str(held["dt"].min()),
            "held_out_last_day": str(held["dt"].max()),
            "held_out_rows": held.height,
            "scored_rows": test.height,
            "scored_stores": test["store_id"].n_unique(),
            **fit_info,
        },
        "groups": groups,
        **({"series_week": series_meta} if series_meta else {}),
        "shelf_life": shelf,
        "frontiers": {
            k: {
                "params": s.params.tolist(),
                "fill": s.curve()[0].tolist(),
                "unsold": s.curve()[1].tolist(),
            }
            for k, s in total.items()
        },
        "wape": {k: wape(q) for k, q in point.items()},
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
            "holdout_stores": holdout_stores,
            "features": features,
            "quantiles": list(quantiles),
            **({"stockout_blind": True} if blind else {}),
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
    def pct(v) -> str:
        return "n/a" if v is None else f"{v:.1%}"

    lines = []
    for g, body in res["groups"].items():
        lines.append(f"\n### {g}: {body['rows']} rows, {body['demand_share']:.1%} of demand")
        lines.append("| baseline | " + " | ".join(f"{t:.0%} fill" for t in TARGETS) + " |")
        lines.append("|---|" + "---|" * len(TARGETS))
        for name, rows in body["compare"].items():
            cells = []
            for r in rows:
                ci = f" ({pct(r['ci95'][0])} to {pct(r['ci95'][1])})" if "ci95" in r else ""
                cells.append(pct(r["reduction"]) + ci)
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    sh = res["shelf_life"]
    lines.append(f"\n### shelf life ({sh['series']} series with a complete window)")
    for life, rows in sh["by_days"].items():
        for t, v in rows.items():
            lines.append(
                f"{life}d @ {float(t):.0%} fill: model unsold {v['model_unsold']:.4f}, "
                f"vs {v['strongest']} {pct(v['reduction_vs_strongest'])}, "
                f"vs ma7 {pct(v['reduction_vs_ma7'])}"
            )
    g = res["gate"]
    lines.append("")
    for t, row in g["targets"].items():
        for label, v in row.items():
            lines.append(
                f"@ {float(t):.0%} fill vs {label}: {v['strongest']} -> {pct(v['reduction'])}"
            )
    verdict = "PASS" if g["passed"] else "FAIL"
    lines.append(
        f"gate: min reduction vs any baseline {pct(g['min_reduction'])} "
        f"(threshold {g['threshold']:.0%}) -> {verdict}"
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", required=True, nargs="+", help="splits in time order")
    ap.add_argument("--out", default="results/gate.json")
    ap.add_argument("--fit-series", type=int, default=15000)
    ap.add_argument("--test-days", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--holdout-stores", type=float, default=0.0)
    ap.add_argument("--portable", action="store_true")
    ap.add_argument("--blind", action="store_true", help="ablation without stock status")
    ap.add_argument("--series-out", help="also write per-series sums for uz.pilot")
    ap.add_argument("--no-hash", action="store_true")
    a = ap.parse_args()
    res = run(
        a.train, a.fit_series, a.test_days, a.rounds, a.seed, not a.no_hash,
        threads=a.threads, holdout_stores=a.holdout_stores, portable=a.portable, blind=a.blind,
        series_out=a.series_out,
    )  # fmt: skip
    res = clean(res)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, allow_nan=False))
    print(report(res))


if __name__ == "__main__":
    main()
