import numpy as np
import polars as pl
import pytest

from uz import data
from uz.features import FEATURES, HISTORY, RULE_COLUMNS, build

EPS = 0.1


@pytest.fixture(scope="module")
def frame(raw):
    """Daily frame with the true demand standing in for recovered demand."""
    df = data.normalize(raw.drop(data.HOURLY))
    return df.with_columns(demand=raw["true_demand"].cast(pl.Float64))


def test_rows_and_nulls(frame):
    f = build(frame, EPS)
    assert f.height == frame.select(data.KEYS).n_unique() * (frame["dt"].n_unique() - HISTORY)
    assert f["day"].min() == HISTORY + 1
    assert sum(f.select(FEATURES + RULE_COLUMNS).null_count().row(0)) == 0


def test_no_leak_from_order_day(frame):
    """Changing what happened on a day must not change that day's features."""
    last = frame["dt"].max()
    on = pl.col("dt") == last
    bumped = frame.with_columns(
        sale_amount=pl.when(on).then(pl.col("sale_amount") * 7 + 3).otherwise("sale_amount"),
        demand=pl.when(on).then(pl.col("demand") * 5 + 1).otherwise("demand"),
        stock_hour6_22_cnt=pl.when(on).then(9).otherwise("stock_hour6_22_cnt").cast(pl.Int16),
    )
    cols = ["scale", *FEATURES, *RULE_COLUMNS]
    a = build(frame, EPS).filter(on).select(cols).to_numpy()
    b = build(bumped, EPS).filter(on).select(cols).to_numpy()
    np.testing.assert_array_equal(a, b)


def test_values_match_manual(frame):
    one = frame.filter((pl.col("store_id") == 2) & (pl.col("product_id") == 5))
    dem, sold = one["demand"].to_numpy(), one["sale_amount"].to_numpy().astype(np.float64)
    row = (
        build(frame, EPS)
        .filter((pl.col("store_id") == 2) & (pl.col("product_id") == 5) & (pl.col("day") == 40))
        .row(0, named=True)
    )
    i = 39  # zero-based index of day 40
    close = lambda a, b: np.isclose(a, b, rtol=1e-5)  # noqa: E731
    assert close(row["lag7"], dem[i - 7]) and close(row["r_lag7"], sold[i - 7])
    assert close(row["mean7"], dem[i - 7 : i].mean())
    assert close(row["r_mean7"], sold[i - 7 : i].mean())
    assert close(row["dow4"], dem[[i - 7, i - 14, i - 21, i - 28]].mean())
    assert close(row["r_std14"], sold[i - 14 : i].std(ddof=1))
    assert close(row["scale"], dem[i - 28 : i].mean() + EPS)
    assert close(row["mean7_r"], row["mean7"] / row["scale"])


def test_promo_base_uses_days_like_the_order_day(frame):
    one = frame.filter((pl.col("store_id") == 1) & (pl.col("product_id") == 7))
    dem, disc = one["demand"].to_numpy(), one["discount"].to_numpy()
    f = build(frame, EPS).filter((pl.col("store_id") == 1) & (pl.col("product_id") == 7))
    checked = set()
    for row in f.iter_rows(named=True):
        i = row["day"] - 1
        past, promo = dem[i - 28 : i], disc[i - 28 : i] < 0.999
        like = promo if disc[i] < 0.999 else ~promo
        want = past[like].mean() if like.any() else past.mean()
        assert np.isclose(row["promo_base"], want, rtol=1e-6), row["day"]
        checked.add(bool(disc[i] < 0.999))
    assert checked == {True, False}


def test_missing_demand_falls_back_to_recorded_sales(frame):
    at = (pl.col("store_id") == 0) & (pl.col("product_id") == 0)
    day33 = frame.filter(at)["dt"][32]
    holed = frame.with_columns(
        demand=pl.when(at & (pl.col("dt") == day33)).then(None).otherwise("demand")
    )
    row = build(holed, EPS).filter(at & (pl.col("day") == 34)).row(0, named=True)
    assert np.isclose(row["lag1"], frame.filter(at)["sale_amount"][32], rtol=1e-6)
