"""Leak-free features: everything describing day t is built from days <= t-1,
plus promo/calendar fields a store knows before placing the order."""

from __future__ import annotations

import polars as pl

from uz.data import IDS, KEYS

HISTORY = 28  # days of history every feature row needs
RATIO = ["lag1", "lag7", "lag14", "mean7", "mean14", "dow4", "std14", "r_mean7"]
PLAIN = ["scale_log", "oos_lag1", "oos_mean7", "disc_mean7", "dow", "discount",
         "holiday_flag", "activity_flag"]  # fmt: skip
CATEGORICAL = IDS
FEATURES = [f"{c}_r" for c in RATIO] + PLAIN + CATEGORICAL
PORTABLE = [f for f in FEATURES if f not in CATEGORICAL]  # usable for stores never seen
STOCK_FEATURES = ["oos_lag1", "oos_mean7"]  # the features that read stock status
PROMO_BELOW = 0.999  # a discount factor under this counts as a promotion day
RULE_COLUMNS = [
    *["lag7", "mean7", "dow4", "std14", "promo_base"],
    *["r_lag7", "r_mean7", "r_dow4", "r_std14", "r_promo_base"],
]


def _stats(e: pl.Expr, prefix: str) -> list[pl.Expr]:
    """Lag and trailing statistics of `e` that end on the previous day, plus the trailing
    28-day mean of `e` on discounted days and on regular days."""
    past = e.shift(1)
    promo = pl.col("discount") < PROMO_BELOW
    split = []
    for tag, mask in (("promo", promo), ("regular", ~promo)):
        total = pl.when(mask).then(e).otherwise(0.0).shift(1).rolling_sum(28).over(KEYS)
        days = mask.cast(pl.Float64).shift(1).rolling_sum(28).over(KEYS)
        split.append(pl.when(days > 0).then(total / days).alias(f"{prefix}mean_{tag}"))
    return [
        *[e.shift(k).over(KEYS).alias(f"{prefix}lag{k}") for k in (1, 7, 14, 21, 28)],
        *[past.rolling_mean(w).over(KEYS).alias(f"{prefix}mean{w}") for w in (7, 14, 28)],
        past.rolling_std(14).over(KEYS).alias(f"{prefix}std14"),
        *split,
    ]


def _promo_base(prefix: str) -> pl.Expr:
    """What sold on recent days like the order day: discounted days if it is discounted,
    regular days if not, falling back to the 28-day mean when there were none."""
    like = pl.when(pl.col("discount") < PROMO_BELOW).then(f"{prefix}mean_promo")
    return pl.coalesce(like.otherwise(f"{prefix}mean_regular"), f"{prefix}mean28").alias(
        f"{prefix}promo_base"
    )


def build(df: pl.DataFrame, eps: float) -> pl.DataFrame:
    """Add features to a frame sorted by (series, day) that has a `demand` column
    (recovered demand; null where it could not be recovered). Rows without full history
    are dropped.

    Unprefixed statistics use the best demand estimate (recovered demand, else recorded
    sales); `r_` statistics use recorded sales only, as a store sees them. `scale`
    (28-day mean demand estimate plus `eps`) normalises targets and lag features so one
    global model serves series of very different volume.
    """
    sold, oos = pl.col("sale_amount"), pl.col("stock_hour6_22_cnt")
    best = pl.coalesce("demand", "sale_amount")
    quad = ["lag7", "lag14", "lag21", "lag28"]
    scale = pl.col("mean28") + eps
    return (
        df.with_columns(day=pl.int_range(1, pl.len() + 1, dtype=pl.Int32).over(KEYS))
        .with_columns(
            *_stats(best, ""),
            *_stats(sold, "r_"),
            oos_lag1=oos.shift(1).over(KEYS),
            oos_mean7=oos.cast(pl.Float32).shift(1).rolling_mean(7).over(KEYS),
            disc_mean7=pl.col("discount").shift(1).rolling_mean(7).over(KEYS),
            dow=pl.col("dt").dt.weekday().cast(pl.Int16),
            observed=oos == 0,
        )
        .filter(pl.col("day") > HISTORY)
        .with_columns(
            _promo_base(""),
            _promo_base("r_"),
            dow4=pl.mean_horizontal(quad),
            r_dow4=pl.mean_horizontal([f"r_{c}" for c in quad]),
            scale=scale,
            scale_log=scale.log(),
        )
        .with_columns((pl.col(c) / pl.col("scale")).alias(f"{c}_r") for c in RATIO)
        .drop("lag21", "lag28", "r_lag21", "r_lag28", "r_lag1", "r_lag14", "r_mean14", "r_mean28")
        .drop("mean_promo", "mean_regular", "r_mean_promo", "r_mean_regular")
    )
