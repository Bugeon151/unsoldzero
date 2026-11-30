"""Leak-free features: everything describing day t is built from days <= t-1,
plus promo/calendar fields a store knows before placing the order."""

from __future__ import annotations

import polars as pl

from uz.data import IDS, KEYS

HISTORY = 28  # days of history every feature row needs
RATIO = ["lag1", "lag7", "lag14", "mean7", "mean14", "dow4", "std14", "clean14"]
PLAIN = [
    "scale_log",
    "oos_lag1",
    "oos_mean7",
    "clean_n14",
    "disc_mean7",
    "dow",
    "discount",
    "holiday_flag",
    "activity_flag",
]
CATEGORICAL = IDS
FEATURES = [f"{c}_r" for c in RATIO] + PLAIN + CATEGORICAL


def _past(e: pl.Expr, k: int = 1) -> pl.Expr:
    return e.shift(k).over(KEYS)


def build(df: pl.DataFrame, eps: float | None = None) -> tuple[pl.DataFrame, float]:
    """Add features to a frame sorted by (series, day). Rows without full history are dropped.

    `scale` (28-day mean of recorded sales plus `eps`) normalises targets and lag features
    so one global model serves series of very different volume. `eps` is returned so the
    same value can be reused when scoring new data.
    """
    s, o = pl.col("sale_amount"), pl.col("stock_hour6_22_cnt")
    ok = o == 0
    out = (
        df.with_columns(day=pl.col("dt").rank("ordinal").over(KEYS).cast(pl.Int32))
        .with_columns(
            lag1=_past(s, 1),
            lag7=_past(s, 7),
            lag14=_past(s, 14),
            lag21=_past(s, 21),
            lag28=_past(s, 28),
            mean7=s.shift(1).rolling_mean(7).over(KEYS),
            mean14=s.shift(1).rolling_mean(14).over(KEYS),
            mean28=s.shift(1).rolling_mean(28).over(KEYS),
            std14=s.shift(1).rolling_std(14).over(KEYS),
            oos_lag1=_past(o, 1),
            oos_mean7=o.cast(pl.Float32).shift(1).rolling_mean(7).over(KEYS),
            clean_sum=pl.when(ok).then(s).otherwise(0.0).shift(1).rolling_sum(14).over(KEYS),
            clean_n14=ok.cast(pl.Float32).shift(1).rolling_sum(14).over(KEYS),
            disc_mean7=pl.col("discount").shift(1).rolling_mean(7).over(KEYS),
            dow=pl.col("dt").dt.weekday().cast(pl.Int16),
            observed=ok,
        )
        .filter(pl.col("day") > HISTORY)
        .with_columns(
            dow4=pl.mean_horizontal("lag7", "lag14", "lag21", "lag28"),
            clean14=pl.when(pl.col("clean_n14") > 0)
            .then(pl.col("clean_sum") / pl.col("clean_n14"))
            .otherwise(pl.col("mean14")),
        )
    )
    if eps is None:
        eps = 0.1 * max(float(out["mean28"].mean() or 0.0), 1e-6)
    scale = pl.col("mean28") + eps
    ratios = [(pl.col(c) / scale).alias(f"{c}_r") for c in RATIO]
    out = out.with_columns(*ratios, scale=scale, scale_log=scale.log()).drop(
        "lag21", "lag28", "clean_sum"
    )
    return out, eps
