import numpy as np
import polars as pl

from uz import data
from uz.features import FEATURES, HISTORY, build

TODAY = {"discount", "holiday_flag", "activity_flag", "dow"}  # known before ordering


def test_rows_and_nulls(raw):
    df = data.normalize(raw)
    f, eps = build(df)
    days = df["dt"].n_unique()
    assert f.height == df.select(data.KEYS).n_unique() * (days - HISTORY)
    assert f["day"].min() == HISTORY + 1
    assert eps > 0
    assert sum(f.select(FEATURES).null_count().row(0)) == 0


def test_no_leak_from_order_day(raw):
    """Changing what happened on a day must not change that day's features."""
    df = data.normalize(raw)
    last = df["dt"].max()
    bumped = df.with_columns(
        sale_amount=pl.when(pl.col("dt") == last)
        .then(pl.col("sale_amount") * 7 + 3)
        .otherwise(pl.col("sale_amount")),
        stock_hour6_22_cnt=pl.when(pl.col("dt") == last)
        .then(9)
        .otherwise(pl.col("stock_hour6_22_cnt"))
        .cast(pl.Int16),
    )
    a, eps = build(df)
    b, _ = build(bumped, eps)
    cols = ["scale", *FEATURES]
    xa = a.filter(pl.col("dt") == last).select(cols).to_numpy()
    xb = b.filter(pl.col("dt") == last).select(cols).to_numpy()
    np.testing.assert_array_equal(xa, xb)


def test_values_match_manual(raw):
    df = data.normalize(raw)
    f, eps = build(df)
    one = df.filter(pl.col("product_id") == 5)["sale_amount"].to_numpy().astype(np.float64)
    row = f.filter((pl.col("product_id") == 5) & (pl.col("day") == 40)).row(0, named=True)
    i = 39  # zero-based index of day 40
    assert np.isclose(row["lag7"], one[i - 7], rtol=1e-5)
    assert np.isclose(row["mean7"], one[i - 7 : i].mean(), rtol=1e-5)
    assert np.isclose(row["dow4"], one[[i - 7, i - 14, i - 21, i - 28]].mean(), rtol=1e-5)
    assert np.isclose(row["scale"], one[i - 28 : i].mean() + eps, rtol=1e-5)
    assert np.isclose(row["mean7_r"], row["mean7"] / row["scale"], rtol=1e-5)


def test_eps_reused(raw):
    df = data.normalize(raw)
    _, eps = build(df)
    f, eps2 = build(df.filter(pl.col("product_id") < 50), eps)
    assert eps2 == eps and f.height > 0
