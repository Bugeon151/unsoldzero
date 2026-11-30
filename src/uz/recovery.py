"""Latent demand recovery ("unconstraining") from hourly sales and stock status.

When a product sells out at some hour, the rest of the day's demand is invisible. Each
series has an intraday demand profile over the trading window (6:00-22:00), learned from
days with no stockout and shrunk toward its product's profile. On a stockout day, sales
made while in stock are divided by the share of the profile those hours cover.
Sales outside the window are kept as recorded.
"""

from __future__ import annotations

import numpy as np

WINDOW = slice(6, 22)  # hours counted by stock_hour6_22_cnt
STRENGTH = 20.0  # prior weight, in units of sales, of the product profile
FLOOR = 0.2  # minimum in-stock share of the profile needed to recover a day


def _sums(values: np.ndarray, codes: np.ndarray, n: int) -> np.ndarray:
    return np.stack([np.bincount(codes, values[:, h], n) for h in range(values.shape[1])], 1)


def overall(hours_sale: np.ndarray, hours_out: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Intraday demand share over the window pooled across all series, shape (16,)."""
    ok = use & ~hours_out[:, WINDOW].any(1)
    tot = hours_sale[ok][:, WINDOW].sum(0, dtype=np.float64)
    return tot / tot.sum()


def profiles(
    hours_sale: np.ndarray,
    hours_out: np.ndarray,
    use: np.ndarray,
    series: np.ndarray,
    product: np.ndarray,
    n_series: int,
    n_product: int,
) -> np.ndarray:
    """Intraday demand share per series, shape (n_series, 16), rows summing to 1.

    Only rows flagged by `use` with no out-of-stock hour in the window contribute.
    `product` gives each row's product code; a series inherits its product's profile in
    proportion to how little it has sold.
    """
    ok = use & ~hours_out[:, WINDOW].any(1)
    w, s, p = hours_sale[ok][:, WINDOW].astype(np.float64), series[ok], product[ok]
    by_product = _sums(w, p, n_product)
    overall = by_product.sum(0) / by_product.sum()
    prod = (by_product + STRENGTH * overall) / (by_product.sum(1, keepdims=True) + STRENGTH)
    by_series = _sums(w, s, n_series)
    owner = np.zeros(n_series, dtype=np.int64)
    owner[series] = product
    return (by_series + STRENGTH * prod[owner]) / (by_series.sum(1, keepdims=True) + STRENGTH)


def recover(
    hours_sale: np.ndarray, hours_out: np.ndarray, profile_rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return (demand, in-stock share of the profile) per row.

    Demand equals recorded sales on days without a stockout, is never below recorded
    sales, and is NaN where the in-stock share is under FLOOR.
    """
    instock = hours_out[:, WINDOW] == 0
    w = hours_sale[:, WINDOW].astype(np.float64)
    total = hours_sale.sum(1, dtype=np.float64)
    share = (profile_rows * instock).sum(1)
    est = (w * instock).sum(1) / np.maximum(share, 1e-9) + (total - w.sum(1))
    demand = np.where(share >= FLOOR, np.maximum(est, total), np.nan)
    return np.where(instock.all(1), total, demand), share
