"""Single-period (one-day shelf life) order backtest on days with fully observed demand.

For an order q and demand d: unsold = max(q - d, 0), lost = max(d - q, 0).
A policy is a family of orders indexed by one scalar (multiplier, safety factor or
quantile); sweeping it traces a fill-rate / unsold frontier. Policies are compared by
unsold volume at the same fill rate, with a bootstrap over series for uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sums:
    """Per-series totals for every point of a policy sweep."""

    name: str
    params: np.ndarray  # (P,)
    unsold: np.ndarray  # (S, P)
    lost: np.ndarray  # (S, P)
    demand: np.ndarray  # (S,)

    def curve(self, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(fill rate, unsold per unit of demand) per sweep point; `w` are optional
        per-series weights such as bootstrap resampling counts."""
        if w is None:
            w = np.ones(self.demand.size)
        tot = w @ self.demand
        return 1.0 - (w @ self.lost) / tot, (w @ self.unsold) / tot


def sweep(name: str, params, orders, demand: np.ndarray, series: np.ndarray, n_series: int) -> Sums:
    """Aggregate a sweep. `orders` yields one order vector per parameter; `series` holds
    integer series codes in [0, n_series)."""
    d = demand.astype(np.float64)
    unsold, lost = [], []
    for q in orders:
        q = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
        unsold.append(np.bincount(series, np.maximum(q - d, 0.0), n_series))
        lost.append(np.bincount(series, np.maximum(d - q, 0.0), n_series))
    return Sums(
        name,
        np.asarray(params, dtype=np.float64),
        np.stack(unsold, 1),
        np.stack(lost, 1),
        np.bincount(series, d, n_series),
    )


def shelf_sweep(name: str, params, targets, demand: np.ndarray, shelf_life: int) -> Sums:
    """Sweep with stock that lasts `shelf_life` days.

    `targets` yields one (series, days) array of order-up-to levels per parameter and
    `demand` has the same shape. Each day the order tops stock up to the target, demand
    takes the oldest units first, and units still unsold on their last day are discarded.
    Stock left when the window closes is counted as unsold as well. With a shelf life of
    one day this equals `sweep`.
    """
    d = demand.astype(np.float64)
    n, days = d.shape
    unsold, lost = [], []
    for target in targets:
        target = np.maximum(np.asarray(target, dtype=np.float64), 0.0)
        stock = np.zeros((n, shelf_life))  # column = age in days, 0 = delivered today
        u, lo = np.zeros(n), np.zeros(n)
        for t in range(days):
            stock[:, 0] = np.maximum(target[:, t] - stock[:, 1:].sum(1), 0.0)
            need = d[:, t].copy()
            for age in range(shelf_life - 1, -1, -1):
                take = np.minimum(stock[:, age], need)
                stock[:, age] -= take
                need -= take
            lo += need
            u += stock[:, -1]
            stock[:, 1:] = stock[:, :-1]
            stock[:, 0] = 0.0
        unsold.append(u + stock.sum(1))
        lost.append(lo)
    return Sums(name, np.asarray(params, dtype=np.float64), np.stack(unsold, 1),
                np.stack(lost, 1), d.sum(1))  # fmt: skip


def unsold_at(fill: np.ndarray, unsold: np.ndarray, target: float) -> float:
    """Unsold-per-demand at a target fill rate by linear interpolation along the frontier;
    NaN if the sweep does not bracket the target."""
    order = np.argsort(fill)
    f, u = fill[order], unsold[order]
    if not f[0] <= target <= f[-1]:
        return float("nan")
    return float(np.interp(target, f, u))


def reduction(model: Sums, base: Sums, target: float, w: np.ndarray | None = None) -> float:
    """Share of the baseline's unsold volume removed by the model at the same fill rate."""
    m = unsold_at(*model.curve(w), target)
    b = unsold_at(*base.curve(w), target)
    return 1.0 - m / b if b > 0 else float("nan")


def bootstrap(
    model: Sums, bases: dict[str, Sums], targets, n: int = 500, seed: int = 0
) -> dict[str, dict[float, tuple[float, float]]]:
    """95% intervals of `reduction` for every baseline and target, resampling series
    with replacement (the same resamples are shared across baselines and targets)."""
    rng = np.random.default_rng(seed)
    s = model.demand.size
    draws = {name: {t: [] for t in targets} for name in bases}
    for _ in range(n):
        w = rng.multinomial(s, np.full(s, 1.0 / s)).astype(np.float64)
        mc = model.curve(w)
        for name, base in bases.items():
            bc = base.curve(w)
            for t in targets:
                m, b = unsold_at(*mc, t), unsold_at(*bc, t)
                draws[name][t].append(1.0 - m / b if b > 0 else np.nan)
    out = {}
    for name, per in draws.items():
        out[name] = {}
        for t, vals in per.items():
            ok = np.isfinite(vals)
            lo, hi = np.percentile(np.asarray(vals)[ok], [2.5, 97.5]) if ok.any() else (np.nan,) * 2
            out[name][t] = (float(lo), float(hi))
    return out
