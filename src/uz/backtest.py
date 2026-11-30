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

    def curve(self, idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(fill rate, unsold per unit of demand) per sweep point, optionally on a resample."""
        u, lo, d = (
            (self.unsold, self.lost, self.demand)
            if idx is None
            else (self.unsold[idx], self.lost[idx], self.demand[idx])
        )
        tot = d.sum()
        return 1.0 - lo.sum(0) / tot, u.sum(0) / tot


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


def unsold_at(fill: np.ndarray, unsold: np.ndarray, target: float) -> float:
    """Unsold-per-demand at a target fill rate by linear interpolation along the frontier;
    NaN if the sweep does not bracket the target."""
    order = np.argsort(fill)
    f, u = fill[order], unsold[order]
    if not f[0] <= target <= f[-1]:
        return float("nan")
    return float(np.interp(target, f, u))


def reduction(model: Sums, base: Sums, target: float, idx: np.ndarray | None = None) -> float:
    """Share of the baseline's unsold volume removed by the model at the same fill rate."""
    m = unsold_at(*model.curve(idx), target)
    b = unsold_at(*base.curve(idx), target)
    return 1.0 - m / b if b > 0 else float("nan")


def bootstrap(
    model: Sums, base: Sums, target: float, n: int = 500, seed: int = 0
) -> tuple[float, float]:
    """95% interval of `reduction` under resampling of series."""
    rng = np.random.default_rng(seed)
    s = model.demand.size
    vals = [reduction(model, base, target, rng.integers(0, s, s)) for _ in range(n)]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
