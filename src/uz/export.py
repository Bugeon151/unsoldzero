"""Export the id-free model and demo data for the static web app.

The model is fitted exactly as in the unseen-store experiment: 20% of stores are kept out,
only days before the official evaluation split are used, and no id features are given.
The demo stores are taken from the stores the model never saw.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from uz import backtest as bt
from uz.data import DAILY, HOURLY, KEYS
from uz.features import PORTABLE, build
from uz.gate import prepare, unseen_stores
from uz.model import fit, predict
from uz.recovery import FLOOR, WINDOW

QUANTILES = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)
HOLDOUT, SEED, TEST_DAYS = 0.2, 0, 7


def flatten(booster: lgb.Booster) -> list[dict]:
    """Trees as parallel arrays: f feature, t threshold, l/r child (negative = ~leaf index),
    v leaf values. A row goes left when its feature value is <= the threshold."""
    trees = []
    for info in booster.dump_model()["tree_info"]:
        f, t, lo, hi, v = [], [], [], [], []

        def walk(node: dict, f=f, t=t, lo=lo, hi=hi, v=v) -> int:
            if "split_feature" not in node:
                v.append(node["leaf_value"])
                return ~(len(v) - 1)
            if node["decision_type"] != "<=":
                raise ValueError("only numerical splits can be exported")
            i = len(f)
            f.append(node["split_feature"])
            t.append(node["threshold"])
            lo.append(0)
            hi.append(0)
            lo[i] = walk(node["left_child"])
            hi[i] = walk(node["right_child"])
            return i

        walk(info["tree_structure"])
        trees.append({"f": f, "t": t, "l": lo, "r": hi, "v": v})
    return trees


def score(trees: list[dict], x: np.ndarray) -> np.ndarray:
    """Reference evaluation of flattened trees (what the browser does)."""
    out = np.zeros(len(x))
    for i, row in enumerate(np.asarray(x, dtype=np.float32)):
        for tr in trees:
            n = 0 if tr["f"] else -1
            while n >= 0:
                n = tr["l"][n] if row[tr["f"][n]] <= tr["t"][n] else tr["r"][n]
            out[i] += tr["v"][~n]
    return out


def demo_store(frame: pl.DataFrame, paths: list[str], store: int, replays: int) -> dict:
    """Daily history of every series of one store plus a few hourly stockout days."""
    daily = frame.filter(pl.col("store_id") == store).sort("product_id", "dt")
    series = []
    for (product,), g in daily.group_by("product_id", maintain_order=True):
        series.append({
            "product": int(product),
            "category": int(g["third_category_id"][0]),
            "sold": [round(float(v), 4) for v in g["sale_amount"]],
            "demand": [None if v is None else round(float(v), 4) for v in g["demand"]],
            "oos": g["stock_hour6_22_cnt"].to_list(),
            "discount": [round(float(v), 3) for v in g["discount"]],
            "holiday": g["holiday_flag"].to_list(),
            "activity": g["activity_flag"].to_list(),
        })  # fmt: skip
    hourly = pl.concat(
        pl.scan_parquet(p).filter(pl.col("store_id") == store).select(*DAILY, *HOURLY).collect()
        for p in paths
    ).join(daily.select("product_id", pl.col("dt").cast(pl.String), "demand"),
           on=["product_id", "dt"])  # fmt: skip
    # days where a midday or afternoon stockout hid a clear share of demand
    hidden = pl.col("demand") - pl.col("sale_amount")
    hourly = hourly.filter(
        pl.col("stock_hour6_22_cnt").is_between(4, 10)
        & (pl.col("demand") / pl.col("sale_amount")).is_between(1.25, 2.5)
    ).sort(hidden, descending=True)
    picks = hourly.unique("product_id", keep="first", maintain_order=True).head(replays)
    replay = [
        {
            "product": r["product_id"],
            "date": r["dt"],
            "sales": [round(v, 4) for v in r["hours_sale"]],
            "out": r["hours_stock_status"],
            "demand": round(r["demand"], 4),
        }
        for r in picks.iter_rows(named=True)
    ]
    dates = daily.filter(pl.col("product_id") == series[0]["product"])["dt"]
    return {"store": store, "dates": [str(d) for d in dates], "series": series, "replay": replay}


def run(
    paths: list[str],
    out: str,
    rounds: int = 200,
    threads: int = 0,
    stores: int = 2,
    check_hash: bool = True,
    demo_only: bool = False,
) -> dict:
    """Write model.json and demo.json; with `demo_only` the model is left as it is."""
    frame, cut, info = prepare(paths, TEST_DAYS, SEED, check_hash)
    unseen = unseen_stores(frame, HOLDOUT, SEED)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"unseen_stores": unseen.len()}

    if not demo_only:
        feats = build(frame, info["scale_eps"])
        hidden = pl.col("store_id").is_in(unseen.implode())
        fit_df = feats.filter((pl.col("day") <= cut) & ~hidden)
        test = feats.filter((pl.col("day") > cut) & hidden & pl.col("demand").is_not_null())
        d = test["demand"].to_numpy().astype(np.float64)
        boosters = [fit(fit_df, q, rounds, threads, PORTABLE) for q in QUANTILES]
        orders = [predict(b, test) for b in boosters]
        zeros = np.zeros(d.size, dtype=np.int64)
        fill, unsold = bt.sweep("unsoldzero", QUANTILES, orders, d, zeros, 1).curve()
        models = [{"q": q, "trees": flatten(b)} for q, b in zip(QUANTILES, boosters, strict=True)]
        sample = test.head(200)
        ref = predict(boosters[0], sample) / sample["scale"].to_numpy()
        got = np.maximum(score(models[0]["trees"], sample.select(PORTABLE).to_numpy()), 0.0)
        np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)
        model = {
            "features": PORTABLE,
            "eps": info["scale_eps"],
            "profile": info["profile"],
            "window": [WINDOW.start, WINDOW.stop],
            "floor": FLOOR,
            "levels": [
                {"q": q, "fill": float(f), "unsold": float(u)}
                for q, f, u in zip(QUANTILES, fill, unsold, strict=True)
            ],
            "models": models,
        }
        (out_dir / "model.json").write_text(json.dumps(model, separators=(",", ":")))
        summary |= {
            "levels": model["levels"],
            "fit_rows": fit_df.height,
            "scored_rows": test.height,
        }

    size = (
        frame.filter(pl.col("store_id").is_in(unseen.implode()))
        .group_by("store_id")
        .agg(n=pl.struct(KEYS).n_unique())
    )
    chosen = size.sort("n", "store_id", descending=[True, False]).head(stores)["store_id"]
    days = frame["dt"].unique().sort()
    demo = {
        "source": "FreshRetailNet-50K (Dingdong-Inc, CC BY 4.0), stores unseen by the model",
        "fit_last_day": str(days[cut - 1]),
        "stores": [demo_store(frame, paths, int(s), 8) for s in chosen],
    }
    (out_dir / "demo.json").write_text(json.dumps(demo, separators=(",", ":")))
    return summary | {"demo_stores": chosen.to_list()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, nargs="+", help="splits in time order")
    ap.add_argument("--out", default="docs/data")
    ap.add_argument("--rounds", type=int, default=200)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--demo-only", action="store_true", help="rewrite demo.json only")
    ap.add_argument("--no-hash", action="store_true")
    a = ap.parse_args()
    res = run(a.data, a.out, a.rounds, a.threads, check_hash=not a.no_hash, demo_only=a.demo_only)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
