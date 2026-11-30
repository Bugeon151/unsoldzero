import datetime as dt

import numpy as np
import polars as pl
import pytest

STORES, PRODUCTS, DAYS = 8, 40, 70


def synth(seed: int = 0) -> pl.DataFrame:
    """Synthetic frame with the dataset's schema plus `true_demand`.

    Demand has weekly seasonality and a promo lift; each product has an intraday profile;
    on about 40% of days stock runs out at an hour boundary and later sales are lost.
    """
    rng = np.random.default_rng(seed)
    n = STORES * PRODUCTS
    t = np.arange(DAYS)
    product = np.tile(np.arange(PRODUCTS), STORES)
    base = rng.lognormal(0.0, 1.0, (n, 1))
    phase = rng.uniform(0, 2 * np.pi, (n, 1))
    promo = rng.random((n, DAYS)) < 0.15
    mean = base * (1 + 0.4 * np.sin(2 * np.pi * (t % 7) / 7 + phase)) * np.where(promo, 1.8, 1.0)
    demand = mean * rng.lognormal(0.0, 0.25, (n, DAYS))

    shape = rng.dirichlet(np.full(16, 5.0), PRODUCTS)  # window hours 6..21 per product
    prof = np.zeros((PRODUCTS, 24))
    prof[:, 6:22] = 0.95 * shape
    prof[:, [5, 22]] = 0.025
    hourly = demand[..., None] * prof[product][:, None, :]
    hourly *= rng.lognormal(0.0, 0.1, hourly.shape)
    hourly *= (demand / hourly.sum(-1))[..., None]

    sold_out = rng.random((n, DAYS)) < 0.4
    start = np.where(sold_out, rng.integers(9, 21, (n, DAYS)), 24)  # first out-of-stock hour
    status = (np.arange(24) >= start[..., None]).astype(np.int64)
    sales = hourly * (status == 0)

    day0 = dt.date(2024, 3, 28)
    sid = np.repeat(np.arange(n), DAYS)
    return pl.DataFrame({
        "city_id": (sid // PRODUCTS) % 3,
        "store_id": sid // PRODUCTS,
        "management_group_id": (sid % PRODUCTS) % 2,
        "first_category_id": (sid % PRODUCTS) % 5,
        "second_category_id": (sid % PRODUCTS) % 7,
        "third_category_id": (sid % PRODUCTS) % 11,
        "product_id": sid % PRODUCTS,
        "dt": [str(day0 + dt.timedelta(days=int(d))) for d in np.tile(t, n)],
        "sale_amount": sales.sum(-1).ravel(),
        "hours_sale": sales.reshape(-1, 24).tolist(),
        "stock_hour6_22_cnt": status[..., 6:22].sum(-1).ravel(),
        "hours_stock_status": status.reshape(-1, 24).tolist(),
        "discount": np.where(promo, 0.8, 1.0).ravel(),
        "holiday_flag": np.zeros(n * DAYS, dtype=np.int64),
        "activity_flag": promo.astype(np.int64).ravel(),
        "true_demand": demand.ravel(),
    })  # fmt: skip


@pytest.fixture(scope="session")
def raw() -> pl.DataFrame:
    return synth()


@pytest.fixture(scope="session")
def path(raw, tmp_path_factory) -> str:
    p = tmp_path_factory.mktemp("data") / "synth.parquet"
    raw.write_parquet(p)
    return str(p)
