import datetime as dt

import numpy as np
import polars as pl
import pytest


def synth(n_series: int = 300, days: int = 70, seed: int = 0) -> pl.DataFrame:
    """Synthetic frame with the dataset's daily schema: weekly seasonality, promo lift,
    and stock caps that censor sales on some days."""
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    base = rng.lognormal(0.0, 1.0, (n_series, 1))
    phase = rng.uniform(0, 2 * np.pi, (n_series, 1))
    season = 1 + 0.4 * np.sin(2 * np.pi * (t % 7) / 7 + phase)
    promo = rng.random((n_series, days)) < 0.15
    mean = base * season * np.where(promo, 1.8, 1.0)
    demand = mean * rng.lognormal(0.0, 0.25, (n_series, days))
    stock = mean * rng.lognormal(0.25, 0.3, (n_series, days))
    out = demand > stock
    start = dt.date(2024, 3, 28)
    sid = np.repeat(np.arange(n_series), days)
    return pl.DataFrame(
        {
            "city_id": sid % 3,
            "store_id": sid % 12,
            "management_group_id": sid % 2,
            "first_category_id": sid % 5,
            "second_category_id": sid % 7,
            "third_category_id": sid % 11,
            "product_id": sid,
            "dt": [str(start + dt.timedelta(days=int(d))) for d in np.tile(t, n_series)],
            "sale_amount": np.minimum(demand, stock).ravel(),
            "stock_hour6_22_cnt": np.where(out, rng.integers(1, 9, (n_series, days)), 0).ravel(),
            "discount": np.where(promo, 0.8, 1.0).ravel(),
            "holiday_flag": np.zeros(n_series * days, dtype=np.int64),
            "activity_flag": promo.astype(np.int64).ravel(),
        }
    )


@pytest.fixture(scope="session")
def raw() -> pl.DataFrame:
    return synth()
